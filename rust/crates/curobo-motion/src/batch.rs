// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity batch motion planning with one isolated planner per slot.
//!
//! Python's `BatchMotionPlanner` shares solver tensors across environments;
//! this port keeps a separate `MotionPlanner` per environment so a failed or
//! mutated problem can never alter another problem's solver state. All slots
//! are constructed once by [`BatchMotionPlanner::new`] and reused by every
//! request. Python-oracle and CUDA parity remain G3-blocked.

use crate::planner::{
    GoalsetSelection, MotionPlanner, MotionPlannerConfig, MotionPlannerResult, PlannerError,
    WaypointPlanOptions,
};
use curobo_collision::Scene;
use curobo_cost::{ToolPoseCriteria, ToolRelativeTransformCriteria, ToolVelocityLimitCriteria};
use curobo_kinematics::Kinematics;
use curobo_solver::LinkInertialUpdate;
use curobo_types::{GoalToolPose, JointState, Tensor};

/// Largest capacity [`BatchMotionPlanner::new`] accepts.
///
/// Every slot owns a fully isolated [`MotionPlanner`], which in turn owns a
/// trajectory optimizer, an IK solver, and collision buffers, so the capacity
/// is a construction cost, not a count of cheap entries. cuRobo deployments
/// batch tens of environments (`max_batch_size` defaults to 32); this cap sits
/// two orders of magnitude above that while keeping one process's planner
/// construction bounded. A larger request is rejected with
/// [`PlannerError::CapacityTooLarge`] before any planner is built.
pub const BATCH_CAPACITY_LIMIT: usize = 1024;

/// One independent planning problem in a batch.
#[derive(Clone, Debug)]
pub enum BatchProblem {
    /// Joint-space start and goal.
    Joint {
        /// Measured or commanded start state.
        start: JointState,
        /// Joint-space goal state.
        goal: JointState,
    },
    /// Tool-pose goal with a joint-space start.
    Pose {
        /// Measured or commanded start state.
        start: JointState,
        /// Named tool-frame goal.
        goal: GoalToolPose,
    },
}

impl BatchProblem {
    fn is_finite(&self) -> bool {
        match self {
            Self::Joint { start, goal } => start.is_finite() && goal.is_finite(),
            Self::Pose { start, goal } => {
                start.is_finite() && goal.position().is_finite() && goal.quaternion().is_finite()
            }
        }
    }
}

/// Outcome of one problem in a batch.
#[derive(Clone, Debug)]
pub enum BatchProblemOutcome {
    /// The underlying planner returned a result; its own success flag decides.
    Planned(MotionPlannerResult),
    /// The problem was rejected before or during its own solve.
    Failed(PlannerError),
}

impl BatchProblemOutcome {
    /// Whether this problem produced a successful trajectory.
    #[must_use]
    pub fn success(&self) -> bool {
        match self {
            Self::Planned(result) => result.any_success(),
            Self::Failed(_) => false,
        }
    }

    /// The typed rejection reason, if the problem failed before a result.
    #[must_use]
    pub const fn error(&self) -> Option<&PlannerError> {
        match self {
            Self::Planned(_) => None,
            Self::Failed(error) => Some(error),
        }
    }

    /// The planned trajectory, when the planner returned one.
    #[must_use]
    pub const fn plan(&self) -> Option<&MotionPlannerResult> {
        match self {
            Self::Planned(result) => Some(result),
            Self::Failed(_) => None,
        }
    }
}

/// Per-problem outcomes in request order.
#[derive(Clone, Debug)]
pub struct BatchPlanResult {
    outcomes: Vec<BatchProblemOutcome>,
    success: Vec<bool>,
}

impl BatchPlanResult {
    /// Outcomes in the same order as the submitted problems.
    pub fn outcomes(&self) -> &[BatchProblemOutcome] {
        &self.outcomes
    }

    /// Per-problem success flags.
    pub fn success(&self) -> &[bool] {
        &self.success
    }

    /// Number of successful problems.
    #[must_use]
    pub fn success_count(&self) -> usize {
        self.success.iter().filter(|flag| **flag).count()
    }

    /// Whether every submitted problem succeeded.
    #[must_use]
    pub fn all_succeeded(&self) -> bool {
        self.success.iter().all(|flag| *flag)
    }
}

/// Reusable batch planner with fixed slot capacity.
pub struct BatchMotionPlanner {
    planners: Vec<MotionPlanner>,
    destroyed: bool,
}

impl BatchMotionPlanner {
    /// Construct one isolated planner per capacity slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::InvalidConfig`] for zero capacity or invalid
    /// budgets, [`PlannerError::CapacityTooLarge`] when `capacity` exceeds
    /// [`BATCH_CAPACITY_LIMIT`], and the underlying solver error if a slot
    /// cannot be built.
    pub fn new(
        kinematics: Kinematics,
        cfg: MotionPlannerConfig,
        capacity: usize,
    ) -> Result<Self, PlannerError> {
        cfg.validate()?;
        if capacity == 0 {
            return Err(PlannerError::InvalidConfig("batch capacity"));
        }
        if capacity > BATCH_CAPACITY_LIMIT {
            return Err(PlannerError::CapacityTooLarge {
                value: capacity,
                maximum: BATCH_CAPACITY_LIMIT,
            });
        }
        let mut planners = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            planners.push(MotionPlanner::new(kinematics.clone(), cfg.clone())?);
        }
        Ok(Self {
            planners,
            destroyed: false,
        })
    }

    /// Number of fixed planning slots.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.planners.len()
    }

    /// Read-only access to one slot's composed planner.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::InvalidInput`] for an out-of-range index.
    pub fn planner(&self, env_idx: usize) -> Result<&MotionPlanner, PlannerError> {
        self.planners
            .get(env_idx)
            .ok_or(PlannerError::InvalidInput("environment index"))
    }

    /// Mutable access to one slot's composed planner.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::InvalidInput`] for an out-of-range index.
    pub fn planner_mut(&mut self, env_idx: usize) -> Result<&mut MotionPlanner, PlannerError> {
        self.planners
            .get_mut(env_idx)
            .ok_or(PlannerError::InvalidInput("environment index"))
    }

    /// Telemetry of one isolated slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::InvalidInput`] for an out-of-range index.
    pub fn telemetry(&self, env_idx: usize) -> Result<&crate::PlannerTelemetry, PlannerError> {
        Ok(self.planner(env_idx)?.telemetry())
    }

    /// Replace the collision world of one environment only.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::InvalidInput`] for an out-of-range index.
    pub fn update_world(&mut self, scene_cfg: Scene, env_idx: usize) -> Result<(), PlannerError> {
        if self.destroyed {
            return Err(PlannerError::Destroyed);
        }
        self.planner_mut(env_idx)?.update_world(scene_cfg)?;
        Ok(())
    }

    /// Replay one environment's seed stream from its first sample.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::InvalidInput`] for an out-of-range index.
    pub fn reset_seed(&mut self, env_idx: usize) -> Result<(), PlannerError> {
        if self.destroyed {
            return Err(PlannerError::Destroyed);
        }
        self.planner_mut(env_idx)?.reset_seed();
        Ok(())
    }

    /// Plan one problem per submitted entry, using that entry's own slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] before solving anything when the
    /// request has more problems than configured slots. Per-problem solver
    /// failures are reported in the result instead of failing the batch.
    pub fn plan(
        &mut self,
        problems: &[BatchProblem],
        max_attempts: usize,
    ) -> Result<BatchPlanResult, PlannerError> {
        if self.destroyed {
            return Err(PlannerError::Destroyed);
        }
        if problems.len() > self.planners.len() {
            return Err(PlannerError::Capacity);
        }

        let mut outcomes = Vec::with_capacity(problems.len());
        for (planner, problem) in self.planners.iter_mut().zip(problems.iter()) {
            if !problem.is_finite() {
                outcomes.push(BatchProblemOutcome::Failed(PlannerError::InvalidInput(
                    "non-finite problem",
                )));
                continue;
            }
            let result = match problem {
                BatchProblem::Joint { start, goal } => {
                    planner.plan_cspace(start, goal, max_attempts)
                }
                BatchProblem::Pose { start, goal } => planner.plan_pose(goal, start, max_attempts),
            };
            let outcome = match result {
                Ok(result) if result.positions().is_finite() => {
                    BatchProblemOutcome::Planned(result)
                }
                Ok(_) => BatchProblemOutcome::Failed(PlannerError::Solver(
                    curobo_solver::TrajOptError::Trajectory(
                        "the solved trajectory is not finite".to_owned(),
                    ),
                )),
                Err(error) => BatchProblemOutcome::Failed(error),
            };
            outcomes.push(outcome);
        }
        let success = outcomes
            .iter()
            .map(BatchProblemOutcome::success)
            .collect::<Vec<_>>();
        Ok(BatchPlanResult { outcomes, success })
    }

    /// Mark every slot as unusable.
    pub fn destroy(&mut self) {
        self.destroyed = true;
        for planner in &mut self.planners {
            planner.destroy();
        }
    }

    /// Whether the batch planner has been destroyed.
    #[must_use]
    pub const fn is_destroyed(&self) -> bool {
        self.destroyed
    }

    fn ensure_active(&self) -> Result<(), PlannerError> {
        if self.destroyed {
            Err(PlannerError::Destroyed)
        } else {
            Ok(())
        }
    }

    fn validate_batch(&self, count: usize) -> Result<usize, PlannerError> {
        if count == 0 {
            return Err(PlannerError::InvalidInput("empty batch"));
        }
        if count > self.planners.len() {
            return Err(PlannerError::Capacity);
        }
        Ok(count)
    }

    fn apply_all(
        &mut self,
        env_idx: Option<usize>,
        mut action: impl FnMut(&mut MotionPlanner) -> Result<(), PlannerError>,
    ) -> Result<(), PlannerError> {
        self.ensure_active()?;
        match env_idx {
            Some(index) => {
                let planner = self
                    .planners
                    .get_mut(index)
                    .ok_or(PlannerError::InvalidInput("environment index"))?;
                action(planner)
            }
            None => {
                for planner in &mut self.planners {
                    action(planner)?;
                }
                Ok(())
            }
        }
    }

    /// Warm every slot with one representative pose request.
    ///
    /// Each slot reuses its own constructed planner; no slot is rebuilt.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction or the first
    /// slot's typed planning error.
    pub fn warmup(
        &mut self,
        start: &JointState,
        goal: &GoalToolPose,
        iterations: usize,
        enable_graph: bool,
    ) -> Result<usize, PlannerError> {
        self.ensure_active()?;
        for planner in &mut self.planners {
            planner.warmup(start, goal, iterations, enable_graph)?;
        }
        Ok(self.planners.len())
    }

    /// Resample a batch of ordered waypoint targets onto the native grid.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] when the batch has more rows than
    /// configured slots and the slot's typed error for invalid targets.
    pub fn prepare_pose_waypoints(
        &self,
        waypoints: &GoalToolPose,
        current: &JointState,
    ) -> Result<GoalToolPose, PlannerError> {
        self.ensure_active()?;
        let count = self.validate_batch(waypoints.batch_size())?;
        if current.rank() != 2 || current.position().shape()[0] != count {
            return Err(PlannerError::InvalidInput(
                "current state batch must match waypoints",
            ));
        }
        if waypoints.num_goalset() != 1 {
            return Err(PlannerError::InvalidInput(
                "waypoints require goalset size one",
            ));
        }
        let links = waypoints.num_links();
        let mut positions = Vec::new();
        let mut quaternions = Vec::new();
        let mut prepared_horizon = 0usize;
        for index in 0..count {
            let goal = slice_goal(waypoints, index)?;
            let start = slice_joint_state(current, index)?;
            let prepared = self.planners[index].prepare_pose_waypoints(&goal, &start)?;
            let shape = prepared.position().shape();
            if shape[0] != 1 || shape[2] != links || shape[3] != 1 {
                return Err(PlannerError::InvalidInput(
                    "prepared waypoint layout does not match request",
                ));
            }
            if index == 0 {
                prepared_horizon = shape[1];
            } else if shape[1] != prepared_horizon {
                return Err(PlannerError::InvalidInput(
                    "prepared waypoint horizons differ across slots",
                ));
            }
            positions.extend_from_slice(prepared.position().data());
            quaternions.extend_from_slice(prepared.quaternion().data());
        }
        let position = Tensor::new(&[count, prepared_horizon, links, 1, 3], positions)
            .map_err(PlannerError::from)?;
        let quaternion = Tensor::new(&[count, prepared_horizon, links, 1, 4], quaternions)
            .map_err(PlannerError::from)?;
        GoalToolPose::new(waypoints.tool_frames().to_vec(), position, quaternion)
            .map_err(PlannerError::from)
    }

    /// Plan one rectilinear pose problem per submitted batch row.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] before solving anything when the
    /// request exceeds the configured slots and the first malformed-shape or
    /// slot error.
    pub fn plan_pose_batch(
        &mut self,
        goals: &GoalToolPose,
        starts: &JointState,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> Result<BatchPlanResult, PlannerError> {
        self.ensure_active()?;
        let count = self.validate_batch(goals.batch_size())?;
        if starts.rank() != 2 || starts.position().shape()[0] != count {
            return Err(PlannerError::InvalidInput(
                "start state batch must match goals",
            ));
        }
        let mut outcomes = Vec::with_capacity(count);
        for index in 0..count {
            let goal = slice_goal(goals, index)?;
            let start = slice_joint_state(starts, index)?;
            if !goal.position().is_finite() || !goal.quaternion().is_finite() || !start.is_finite()
            {
                outcomes.push(BatchProblemOutcome::Failed(PlannerError::InvalidInput(
                    "non-finite problem",
                )));
                continue;
            }
            let result = self.planners[index].plan_pose_with_graph_attempt(
                &goal,
                &start,
                max_attempts,
                enable_graph_attempt,
            );
            outcomes.push(outcome_from_result(result));
        }
        Ok(BatchPlanResult::from_outcomes(outcomes))
    }

    /// Plan one joint-space problem per submitted batch row.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] before solving anything when the
    /// request exceeds the configured slots and the first malformed-shape or
    /// slot error.
    pub fn plan_cspace_batch(
        &mut self,
        goals: &JointState,
        starts: &JointState,
        max_attempts: usize,
        enable_graph_attempt: usize,
    ) -> Result<BatchPlanResult, PlannerError> {
        self.ensure_active()?;
        if goals.rank() != 2 {
            return Err(PlannerError::InvalidInput(
                "goal state must be [batch, dof]",
            ));
        }
        let count = self.validate_batch(goals.position().shape()[0])?;
        if starts.rank() != 2 || starts.position().shape()[0] != count {
            return Err(PlannerError::InvalidInput(
                "start state batch must match goals",
            ));
        }
        let mut outcomes = Vec::with_capacity(count);
        for index in 0..count {
            let goal = slice_joint_state(goals, index)?;
            let start = slice_joint_state(starts, index)?;
            if !goal.is_finite() || !start.is_finite() {
                outcomes.push(BatchProblemOutcome::Failed(PlannerError::InvalidInput(
                    "non-finite problem",
                )));
                continue;
            }
            let result = self.planners[index].plan_cspace_with_graph_attempt(
                &start,
                &goal,
                max_attempts,
                enable_graph_attempt,
            );
            outcomes.push(outcome_from_result(result));
        }
        Ok(BatchPlanResult::from_outcomes(outcomes))
    }

    /// Plan one ordered waypoint problem per submitted batch row.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] before solving anything when the
    /// request exceeds the configured slots, an option error, or the first
    /// malformed-shape error.
    pub fn plan_pose_waypoints(
        &mut self,
        waypoints: &GoalToolPose,
        current: &JointState,
        max_attempts: usize,
        options: WaypointPlanOptions,
    ) -> Result<BatchPlanResult, PlannerError> {
        self.ensure_active()?;
        options.validate()?;
        let count = self.validate_batch(waypoints.batch_size())?;
        if current.rank() != 2 || current.position().shape()[0] != count {
            return Err(PlannerError::InvalidInput(
                "current state batch must match waypoints",
            ));
        }
        if waypoints.num_goalset() != 1 {
            return Err(PlannerError::InvalidInput(
                "waypoints require goalset size one",
            ));
        }
        let horizon = waypoints.horizon();
        let mut outcomes = Vec::with_capacity(count);
        for index in 0..count {
            let row = slice_goal(waypoints, index)?;
            let start = slice_joint_state(current, index)?;
            if !row.position().is_finite() || !row.quaternion().is_finite() || !start.is_finite() {
                outcomes.push(BatchProblemOutcome::Failed(PlannerError::InvalidInput(
                    "non-finite problem",
                )));
                continue;
            }
            let goals = (0..horizon)
                .map(|step| slice_goal_step(&row, step))
                .collect::<Result<Vec<_>, _>>()?;
            let result = self.planners[index].plan_pose_waypoints_with_options(
                &goals,
                &start,
                max_attempts,
                options,
            );
            outcomes.push(outcome_from_result(result));
        }
        Ok(BatchPlanResult::from_outcomes(outcomes))
    }

    /// Select one reachable grasp goal-set entry per submitted batch row.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] before solving anything when the
    /// request exceeds the configured slots and the first slot error.
    pub fn select_grasp_goalset(
        &mut self,
        goal: &GoalToolPose,
        current: &JointState,
    ) -> Result<Vec<GoalsetSelection>, PlannerError> {
        self.ensure_active()?;
        let count = self.validate_batch(goal.batch_size())?;
        if current.rank() != 2 || current.position().shape()[0] != count {
            return Err(PlannerError::InvalidInput(
                "current state batch must match goals",
            ));
        }
        let dof = self.planners[0].joint_names().len();
        let mut selections = Vec::with_capacity(count);
        for index in 0..count {
            let row = slice_goal(goal, index)?;
            let start = slice_joint_state(current, index)?;
            if !row.position().is_finite() || !row.quaternion().is_finite() || !start.is_finite() {
                selections.push(GoalsetSelection {
                    success: false,
                    goalset_index: 0,
                    solution: vec![0.0; dof],
                });
                continue;
            }
            selections.push(self.planners[index].select_grasp_goalset(&row, &start)?);
        }
        Ok(selections)
    }

    /// Plan an approach-to-grasp waypoint pair for every submitted batch row.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Capacity`] before solving anything when the
    /// request exceeds the configured slots and the first slot error.
    pub fn plan_grasp(
        &mut self,
        approach: &GoalToolPose,
        grasp: &GoalToolPose,
        current: &JointState,
        max_attempts: usize,
    ) -> Result<BatchPlanResult, PlannerError> {
        self.ensure_active()?;
        let count = self.validate_batch(grasp.batch_size())?;
        if approach.batch_size() != count {
            return Err(PlannerError::InvalidInput(
                "approach and grasp batches must match",
            ));
        }
        if current.rank() != 2 || current.position().shape()[0] != count {
            return Err(PlannerError::InvalidInput(
                "current state batch must match grasp goals",
            ));
        }
        let mut outcomes = Vec::with_capacity(count);
        for index in 0..count {
            let approach_row = slice_goal(approach, index)?;
            let grasp_row = slice_goal(grasp, index)?;
            let start = slice_joint_state(current, index)?;
            if !approach_row.position().is_finite()
                || !approach_row.quaternion().is_finite()
                || !grasp_row.position().is_finite()
                || !grasp_row.quaternion().is_finite()
                || !start.is_finite()
            {
                outcomes.push(BatchProblemOutcome::Failed(PlannerError::InvalidInput(
                    "non-finite problem",
                )));
                continue;
            }
            let result =
                self.planners[index].plan_grasp(&start, &approach_row, &grasp_row, max_attempts);
            outcomes.push(outcome_from_result(result));
        }
        Ok(BatchPlanResult::from_outcomes(outcomes))
    }

    /// Clear every slot's collision world while retaining capacities.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction.
    pub fn clear_scene_cache(&mut self) -> Result<(), PlannerError> {
        self.ensure_active()?;
        for planner in &mut self.planners {
            planner.clear_scene_cache();
        }
        Ok(())
    }

    /// Reset every slot's seed stream and graph state.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction.
    pub fn reset_seeds(&mut self) -> Result<(), PlannerError> {
        self.ensure_active()?;
        for planner in &mut self.planners {
            planner.reset_seed();
        }
        Ok(())
    }

    /// Enable or disable one link's collision contribution in one or all slots.
    ///
    /// `env_idx = None` applies the update to every slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction,
    /// [`PlannerError::InvalidInput`] for an out-of-range slot or unknown link.
    pub fn enable_link_collision(
        &mut self,
        env_idx: Option<usize>,
        link: &str,
        enabled: bool,
    ) -> Result<(), PlannerError> {
        self.apply_all(env_idx, |planner| {
            planner.enable_link_collision(link, enabled)
        })
    }

    /// Replace selected inertial fields of one link in one or all slots.
    ///
    /// `env_idx = None` applies the update to every slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction,
    /// [`PlannerError::InvalidInput`] for an out-of-range slot, unknown link,
    /// or empty update.
    pub fn update_link_inertial_parts(
        &mut self,
        env_idx: Option<usize>,
        link: &str,
        mass: Option<f32>,
        com: Option<[f32; 3]>,
        inertia: Option<[f32; 6]>,
    ) -> Result<(), PlannerError> {
        self.apply_all(env_idx, |planner| {
            planner.update_link_inertial_parts(link, mass, com, inertia)
        })
    }

    /// Replace selected fields of several link inertials in one or all slots.
    ///
    /// `env_idx = None` applies the update to every slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction,
    /// [`PlannerError::InvalidInput`] for an out-of-range slot, unknown link,
    /// or empty update.
    pub fn update_links_inertial_parts(
        &mut self,
        env_idx: Option<usize>,
        updates: &[LinkInertialUpdate],
    ) -> Result<(), PlannerError> {
        self.apply_all(env_idx, |planner| {
            planner.update_links_inertial_parts(updates)
        })
    }

    /// Replace tool-pose criteria in one or all slots.
    ///
    /// `env_idx = None` applies the update to every slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction or the slot's
    /// typed criteria error.
    pub fn update_tool_pose_criteria(
        &mut self,
        env_idx: Option<usize>,
        updates: &[(String, ToolPoseCriteria)],
    ) -> Result<(), PlannerError> {
        self.apply_all(env_idx, |planner| {
            planner.update_tool_pose_criteria(updates)
        })
    }

    /// Replace relative-transform criteria in one or all slots.
    ///
    /// `env_idx = None` applies the update to every slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction or the slot's
    /// typed criteria error.
    pub fn update_tool_relative_transform_criteria(
        &mut self,
        env_idx: Option<usize>,
        updates: &[(String, ToolRelativeTransformCriteria)],
    ) -> Result<(), PlannerError> {
        self.apply_all(env_idx, |planner| {
            planner.update_tool_relative_transform_criteria(updates)
        })
    }

    /// Replace tool velocity-limit criteria in one or all slots.
    ///
    /// `env_idx = None` applies the update to every slot.
    ///
    /// # Errors
    ///
    /// Returns [`PlannerError::Destroyed`] after destruction or the slot's
    /// typed criteria error.
    pub fn update_tool_velocity_limit_criteria(
        &mut self,
        env_idx: Option<usize>,
        updates: &[(String, ToolVelocityLimitCriteria)],
    ) -> Result<(), PlannerError> {
        self.apply_all(env_idx, |planner| {
            planner.update_tool_velocity_limit_criteria(updates)
        })
    }
}

impl BatchPlanResult {
    fn from_outcomes(outcomes: Vec<BatchProblemOutcome>) -> Self {
        let success = outcomes
            .iter()
            .map(BatchProblemOutcome::success)
            .collect::<Vec<_>>();
        Self { outcomes, success }
    }
}

fn outcome_from_result(result: Result<MotionPlannerResult, PlannerError>) -> BatchProblemOutcome {
    match result {
        Ok(result) if result.positions().is_finite() => BatchProblemOutcome::Planned(result),
        Ok(_) => BatchProblemOutcome::Failed(PlannerError::Solver(
            curobo_solver::TrajOptError::Trajectory(
                "the solved trajectory is not finite".to_owned(),
            ),
        )),
        Err(error) => BatchProblemOutcome::Failed(error),
    }
}

fn slice_joint_state(state: &JointState, batch_index: usize) -> Result<JointState, PlannerError> {
    let shape = state.position().shape();
    if shape.len() != 2 {
        return Err(PlannerError::InvalidInput(
            "joint state must have shape [batch, dof]",
        ));
    }
    let dof = shape[1];
    let data = state.position().data();
    let start = batch_index * dof;
    let end = start + dof;
    let position = Tensor::new(&[1, dof], data[start..end].to_vec()).map_err(PlannerError::from)?;
    JointState::from_position(position, state.joint_names().map(<[String]>::to_vec))
        .map_err(PlannerError::from)
}

fn slice_goal(goal: &GoalToolPose, batch_index: usize) -> Result<GoalToolPose, PlannerError> {
    let shape = goal.position().shape();
    if shape.len() != 5 {
        return Err(PlannerError::InvalidInput(
            "goal poses must have shape [batch, horizon, links, goalset, 3]",
        ));
    }
    let horizon = shape[1];
    let links = shape[2];
    let goalset = shape[3];
    let per_position = horizon * links * goalset * 3;
    let per_quaternion = horizon * links * goalset * 4;
    let position_data = goal.position().data();
    let quaternion_data = goal.quaternion().data();
    let position_start = batch_index * per_position;
    let quaternion_start = batch_index * per_quaternion;
    let position = Tensor::new(
        &[1, horizon, links, goalset, 3],
        position_data[position_start..position_start + per_position].to_vec(),
    )
    .map_err(PlannerError::from)?;
    let quaternion = Tensor::new(
        &[1, horizon, links, goalset, 4],
        quaternion_data[quaternion_start..quaternion_start + per_quaternion].to_vec(),
    )
    .map_err(PlannerError::from)?;
    GoalToolPose::new(goal.tool_frames().to_vec(), position, quaternion).map_err(PlannerError::from)
}

fn slice_goal_step(goal: &GoalToolPose, step: usize) -> Result<GoalToolPose, PlannerError> {
    let links = goal.num_links();
    let per_position = links * 3;
    let per_quaternion = links * 4;
    let position_data = goal.position().data();
    let quaternion_data = goal.quaternion().data();
    let position_start = step * per_position;
    let quaternion_start = step * per_quaternion;
    let position = Tensor::new(
        &[1, 1, links, 1, 3],
        position_data[position_start..position_start + per_position].to_vec(),
    )
    .map_err(PlannerError::from)?;
    let quaternion = Tensor::new(
        &[1, 1, links, 1, 4],
        quaternion_data[quaternion_start..quaternion_start + per_quaternion].to_vec(),
    )
    .map_err(PlannerError::from)?;
    GoalToolPose::new(goal.tool_frames().to_vec(), position, quaternion).map_err(PlannerError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use curobo_model::{CollisionSphere, KinematicsCfg, KinematicsModel, SphereBuffer, UrdfModel};
    use curobo_types::Pose;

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

    fn two_link_kinematics(with_spheres: bool) -> Kinematics {
        let collision_link_names = if with_spheres {
            vec!["link1".to_owned(), "link2".to_owned(), "tool".to_owned()]
        } else {
            Vec::new()
        };
        let collision_spheres = with_spheres.then(|| {
            vec![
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
            ]
        });
        let cfg = KinematicsCfg {
            format_version: None,
            grasp_contact_link_names: None,
            asset_root_path: None,
            base_link: "base".to_owned(),
            collision_link_names,
            collision_sphere_buffer: Some(SphereBuffer::Scalar(0.0)),
            collision_spheres,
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
            .expect("the joint state is valid")
    }

    fn joint_state_batch(rows: &[[f32; 2]]) -> JointState {
        let mut data = Vec::with_capacity(rows.len() * 2);
        for row in rows {
            data.extend_from_slice(row);
        }
        let tensor = Tensor::new(&[rows.len(), 2], data).expect("the batch layout is valid");
        JointState::from_position(tensor, Some(vec!["j1".to_owned(), "j2".to_owned()]))
            .expect("the batch state is valid")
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
        GoalToolPose::from_poses(&[("tool".to_owned(), pose)], 1).expect("the tool goal builds")
    }

    fn goals_from(kinematics: &Kinematics, rows: &[[f32; 2]]) -> GoalToolPose {
        let mut positions = Vec::with_capacity(rows.len() * 3);
        let mut quaternions = Vec::with_capacity(rows.len() * 4);
        for row in rows {
            let goal = goal_from(kinematics, row);
            positions.extend_from_slice(goal.position().data());
            quaternions.extend_from_slice(goal.quaternion().data());
        }
        let position = Tensor::new(&[rows.len(), 1, 1, 1, 3], positions)
            .expect("the goal position layout is valid");
        let quaternion = Tensor::new(&[rows.len(), 1, 1, 1, 4], quaternions)
            .expect("the goal quaternion layout is valid");
        GoalToolPose::new(vec!["tool".to_owned()], position, quaternion)
            .expect("the batch goal builds")
    }

    fn end_configuration(result: &MotionPlannerResult) -> Vec<f32> {
        let positions = result.positions();
        let shape = positions.shape();
        let steps = shape[1];
        let dof = shape[2];
        positions.data()[(steps - 1) * dof..steps * dof].to_vec()
    }

    #[test]
    fn batch_gaps_warmup_waypoints_and_grasp() {
        let kinematics = two_link_kinematics(true);
        let mut batch =
            BatchMotionPlanner::new(kinematics.clone(), MotionPlannerConfig::default(), 2)
                .expect("the batch planner builds");
        let starts = joint_state_batch(&[[0.0, 0.0], [0.2, -0.1]]);
        let warmup_goal = goal_from(&kinematics, &[0.15, -0.1]);
        assert_eq!(
            batch
                .warmup(&joint_state(&[0.0, 0.0]), &warmup_goal, 1, false)
                .expect("all slots warm"),
            2
        );
        for env_idx in 0..2 {
            assert!(batch.telemetry(env_idx).expect("a slot").calls >= 1);
        }

        let targets = [[0.25_f32, -0.15], [0.45, 0.05]];
        let waypoints = goals_from(&kinematics, &targets);
        let prepared = batch
            .prepare_pose_waypoints(&waypoints, &starts)
            .expect("waypoints prepare for every slot");
        assert_eq!(prepared.position().shape(), &[2, 81, 1, 1, 3]);
        assert_eq!(prepared.quaternion().shape(), &[2, 81, 1, 1, 4]);
        let planned = batch
            .plan_pose_waypoints(
                &waypoints,
                &starts,
                2,
                WaypointPlanOptions {
                    path_tolerance: [0.05, 0.2],
                    final_tolerance: [0.05, 0.2],
                    track_orientation: true,
                },
            )
            .expect("the waypoint batch solves");
        assert_eq!(planned.success(), &[true, true]);
        for (index, target) in targets.iter().enumerate() {
            let end = end_configuration(planned.outcomes()[index].plan().expect("a plan"));
            assert!((end[0] - target[0]).abs() <= 0.05);
            assert!((end[1] - target[1]).abs() <= 0.05);
        }

        let approach_targets = [[0.15_f32, -0.1], [0.35, 0.0]];
        let approach = goals_from(&kinematics, &approach_targets);
        let selections = batch
            .select_grasp_goalset(&waypoints, &starts)
            .expect("goalset selection runs per slot");
        assert_eq!(selections.len(), 2);
        assert!(selections.iter().all(|selection| selection.success));
        assert!(
            selections
                .iter()
                .all(|selection| selection.goalset_index == 0)
        );
        let grasp = batch
            .plan_grasp(&approach, &waypoints, &starts, 2)
            .expect("the grasp batch solves");
        assert_eq!(grasp.success(), &[true, true]);
        for (index, target) in targets.iter().enumerate() {
            let end = end_configuration(grasp.outcomes()[index].plan().expect("a plan"));
            assert!((end[0] - target[0]).abs() <= 0.05);
            assert!((end[1] - target[1]).abs() <= 0.05);
        }
    }

    #[test]
    fn batch_per_env_updates_are_isolated() {
        let mut batch =
            BatchMotionPlanner::new(two_link_kinematics(true), MotionPlannerConfig::default(), 2)
                .expect("the batch planner builds");
        assert!(
            batch
                .planner(0)
                .expect("slot zero")
                .link_collision_enabled("link1")
        );
        assert!(
            batch
                .planner(1)
                .expect("slot one")
                .link_collision_enabled("link1")
        );
        batch
            .enable_link_collision(Some(0), "link1", false)
            .expect("slot zero disables link1");
        assert!(
            !batch
                .planner(0)
                .expect("slot zero")
                .link_collision_enabled("link1")
        );
        assert!(
            batch
                .planner(1)
                .expect("slot one")
                .link_collision_enabled("link1")
        );
        batch
            .enable_link_collision(None, "link1", false)
            .expect("every slot disables link1");
        assert!(
            !batch
                .planner(1)
                .expect("slot one")
                .link_collision_enabled("link1")
        );
        assert_eq!(
            batch.enable_link_collision(Some(0), "missing", false),
            Err(PlannerError::InvalidInput("unknown link"))
        );
        assert_eq!(
            batch.enable_link_collision(Some(5), "link1", false),
            Err(PlannerError::InvalidInput("environment index"))
        );

        batch
            .update_link_inertial_parts(Some(0), "link1", Some(2.0), None, None)
            .expect("slot zero updates its inertial");
        batch
            .update_link_inertial_parts(Some(1), "link1", Some(3.0), None, None)
            .expect("slot one updates its inertial");
        assert_eq!(
            batch
                .planner(0)
                .expect("slot zero")
                .link_inertial("link1")
                .map(|i| i.mass),
            Some(2.0)
        );
        assert_eq!(
            batch
                .planner(1)
                .expect("slot one")
                .link_inertial("link1")
                .map(|i| i.mass),
            Some(3.0)
        );
        batch
            .update_links_inertial_parts(None, &[("link1".to_owned(), Some(4.0), None, None)])
            .expect("every slot updates its inertial");
        for env_idx in 0..2 {
            assert_eq!(
                batch
                    .planner(env_idx)
                    .expect("a slot")
                    .link_inertial("link1")
                    .map(|i| i.mass),
                Some(4.0)
            );
        }
        assert!(matches!(
            batch.update_link_inertial_parts(Some(0), "missing", Some(1.0), None, None),
            Err(PlannerError::InvalidInput("unknown link"))
        ));

        let pose_criteria = vec![("tool".to_owned(), ToolPoseCriteria::default())];
        let relative_criteria = vec![("tool".to_owned(), ToolRelativeTransformCriteria::default())];
        let velocity_criteria = vec![("tool".to_owned(), ToolVelocityLimitCriteria::default())];
        batch
            .update_tool_pose_criteria(Some(0), &pose_criteria)
            .expect("slot zero pose criteria");
        batch
            .update_tool_pose_criteria(None, &pose_criteria)
            .expect("all pose criteria");
        batch
            .update_tool_relative_transform_criteria(Some(1), &relative_criteria)
            .expect("slot one relative criteria");
        batch
            .update_tool_velocity_limit_criteria(None, &velocity_criteria)
            .expect("all velocity criteria");
        assert!(
            batch
                .update_tool_pose_criteria(
                    Some(0),
                    &[("missing".to_owned(), ToolPoseCriteria::default())],
                )
                .is_err()
        );
        assert!(
            batch
                .update_tool_relative_transform_criteria(
                    None,
                    &[(
                        "missing".to_owned(),
                        ToolRelativeTransformCriteria::default()
                    )],
                )
                .is_err()
        );
        assert!(
            batch
                .update_tool_velocity_limit_criteria(
                    Some(1),
                    &[("missing".to_owned(), ToolVelocityLimitCriteria::default())],
                )
                .is_err()
        );
        batch.clear_scene_cache().expect("clear every slot");
        batch.reset_seeds().expect("reset every slot");
    }

    #[test]
    fn batch_gap_methods_after_destroy_are_typed() {
        let kinematics = two_link_kinematics(false);
        let mut batch =
            BatchMotionPlanner::new(kinematics.clone(), MotionPlannerConfig::default(), 2)
                .expect("the batch planner builds");
        let starts = joint_state_batch(&[[0.0, 0.0], [0.1, 0.1]]);
        let goals = goals_from(&kinematics, &[[0.2, -0.1], [0.3, 0.0]]);
        batch.destroy();
        assert_eq!(batch.clear_scene_cache(), Err(PlannerError::Destroyed));
        assert_eq!(batch.reset_seeds(), Err(PlannerError::Destroyed));
        assert_eq!(
            batch.enable_link_collision(None, "link1", false),
            Err(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.warmup(
                &joint_state(&[0.0, 0.0]),
                &goal_from(&kinematics, &[0.2, -0.1]),
                1,
                false
            ),
            Err(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.prepare_pose_waypoints(&goals, &starts),
            Err(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.plan_pose_batch(&goals, &starts, 1, 0).err(),
            Some(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.plan_cspace_batch(&starts, &starts, 1, 0).err(),
            Some(PlannerError::Destroyed)
        );
        assert_eq!(
            batch
                .plan_pose_waypoints(&goals, &starts, 1, WaypointPlanOptions::default(),)
                .err(),
            Some(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.select_grasp_goalset(&goals, &starts),
            Err(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.plan_grasp(&goals, &goals, &starts, 1).err(),
            Some(PlannerError::Destroyed)
        );
        assert_eq!(
            batch.update_tool_pose_criteria(
                None,
                &[("tool".to_owned(), ToolPoseCriteria::default())],
            ),
            Err(PlannerError::Destroyed)
        );
    }
}
