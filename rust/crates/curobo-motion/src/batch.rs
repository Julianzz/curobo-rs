// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-capacity batch motion planning with one isolated planner per slot.
//!
//! Python's `BatchMotionPlanner` shares solver tensors across environments;
//! this port keeps a separate `MotionPlanner` per environment so a failed or
//! mutated problem can never alter another problem's solver state. All slots
//! are constructed once by [`BatchMotionPlanner::new`] and reused by every
//! request. Python-oracle and CUDA parity remain G3-blocked.

use crate::planner::{MotionPlanner, MotionPlannerConfig, MotionPlannerResult, PlannerError};
use curobo_collision::Scene;
use curobo_kinematics::Kinematics;
use curobo_types::{GoalToolPose, JointState};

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
        self.planner_mut(env_idx)?.update_world(scene_cfg);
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
}
