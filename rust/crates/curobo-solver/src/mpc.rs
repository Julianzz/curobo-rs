// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-target joint and Cartesian model-predictive control.
//!
//! [`MpcController`] owns one trajectory optimizer created by [`MpcController::setup`].
//! A control step only copies data into buffers that were allocated during setup or
//! an update call; no solver, planner, tensor, or goal is constructed in the hot
//! path. Joint-limit projection keeps every predicted state inside the configured
//! limits, and optimization failures are reported as typed statuses instead of
//! panicking.

use thiserror::Error;

use curobo_kinematics::Kinematics;
use curobo_types::{GoalToolPose, JointState, Tensor};

use crate::trajopt::{TrajOptConfig, TrajOptSolver};

/// Errors reported for controller setup, goal updates, and control steps.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum MpcError {
    /// A control step was requested before a goal and a measured state were set.
    #[error("MPC controller is not initialized")]
    Uninitialized,
    /// A requested batch capacity exceeds the multi-environment limit.
    #[error("MPC batch capacity {value} exceeds the maximum {maximum}")]
    CapacityTooLarge {
        /// Rejected environment count.
        value: usize,
        /// Largest supported environment count.
        maximum: usize,
    },
    /// The controller configuration is not usable.
    #[error("invalid MPC configuration: {0}")]
    InvalidConfig(&'static str),
    /// An input had an unsupported shape, a non-finite value, or an invalid index.
    #[error("invalid MPC input: {0}")]
    InvalidInput(&'static str),
    /// A requested goal state is outside the robot's joint limits.
    #[error("goal joint {index} value {value} is outside [{lower}, {upper}]")]
    GoalLimitViolation {
        /// Zero-based joint index in model order.
        index: usize,
        /// Rejected goal value.
        value: f32,
        /// Lower joint limit.
        lower: f32,
        /// Upper joint limit.
        upper: f32,
    },
    /// A measured state is outside the robot's joint limits.
    #[error("state joint {index} value {value} is outside [{lower}, {upper}]")]
    StateLimitViolation {
        /// Zero-based joint index in model order.
        index: usize,
        /// Rejected state value.
        value: f32,
        /// Lower joint limit.
        lower: f32,
        /// Upper joint limit.
        upper: f32,
    },
    /// A Cartesian goal could not be converted to a fixed joint target.
    #[error("Cartesian MPC goal was rejected: {0}")]
    CartesianGoal(String),
    /// A graph-seeded MPC operation is unavailable in this controller.
    #[error("MPC graph seeding is unsupported: {0}")]
    GraphSeedUnsupported(&'static str),
}

/// A validated group of relative tool-frame transforms.
///
/// Each entry is expressed relative to one moving reference tool frame, with
/// position shape `[groups, tool_frames, 3]` and quaternion shape
/// `[groups, tool_frames, 4]` in `wxyz` order.
#[derive(Clone, Debug, PartialEq)]
pub struct MpcRelativeTransformTarget {
    /// Tool frame that defines the moving reference.
    pub reference_tool_frame: String,
    /// Ordered tool-frame names matching the link dimension.
    pub tool_frames: Vec<String>,
    /// Relative translations `[groups, links, 3]`.
    pub position: Tensor,
    /// Relative rotations `[groups, links, 4]` in `wxyz` order.
    pub quaternion: Tensor,
}

impl MpcRelativeTransformTarget {
    /// Build and validate a relative transform target.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for empty or repeated frame names, a
    /// reference frame outside `tool_frames`, mismatched or non-finite tensors,
    /// or a zero-norm quaternion.
    pub fn new(
        reference_tool_frame: String,
        tool_frames: Vec<String>,
        position: Tensor,
        quaternion: Tensor,
    ) -> Result<Self, MpcError> {
        let target = Self {
            reference_tool_frame,
            tool_frames,
            position,
            quaternion,
        };
        target.validate()?;
        Ok(target)
    }

    /// Validate frame metadata, tensor shapes, finiteness, and quaternion norms.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for any invalid field.
    pub fn validate(&self) -> Result<(), MpcError> {
        if self.tool_frames.is_empty() {
            return Err(MpcError::InvalidInput(
                "relative target requires at least one tool frame",
            ));
        }
        if self.tool_frames.iter().any(|frame| frame.trim().is_empty()) {
            return Err(MpcError::InvalidInput(
                "relative target tool frames must be non-empty",
            ));
        }
        for (index, frame) in self.tool_frames.iter().enumerate() {
            if self.tool_frames[..index].contains(frame) {
                return Err(MpcError::InvalidInput(
                    "relative target tool frames must be unique",
                ));
            }
        }
        if !self.tool_frames.contains(&self.reference_tool_frame) {
            return Err(MpcError::InvalidInput(
                "relative target reference frame must be in tool_frames",
            ));
        }
        let position_shape = self.position.shape();
        let quaternion_shape = self.quaternion.shape();
        if position_shape.len() != 3 || position_shape[2] != 3 {
            return Err(MpcError::InvalidInput(
                "relative target position must have shape [groups, tool_frames, 3]",
            ));
        }
        if quaternion_shape.len() != 3 || quaternion_shape[2] != 4 {
            return Err(MpcError::InvalidInput(
                "relative target quaternion must have shape [groups, tool_frames, 4]",
            ));
        }
        if position_shape[0] == 0 || position_shape[1] != self.tool_frames.len() {
            return Err(MpcError::InvalidInput(
                "relative target group or tool-frame dimension does not match metadata",
            ));
        }
        if position_shape[..2] != quaternion_shape[..2] {
            return Err(MpcError::InvalidInput(
                "relative target position and quaternion shapes must agree",
            ));
        }
        if self.position.data().iter().any(|value| !value.is_finite())
            || self
                .quaternion
                .data()
                .iter()
                .any(|value| !value.is_finite())
        {
            return Err(MpcError::InvalidInput(
                "relative target values must be finite",
            ));
        }
        for quaternion in self.quaternion.data().chunks_exact(4) {
            let norm_sq = quaternion.iter().map(|value| value * value).sum::<f32>();
            if norm_sq <= 0.0 || !norm_sq.is_finite() {
                return Err(MpcError::InvalidInput(
                    "relative target quaternions must have nonzero norm",
                ));
            }
        }
        Ok(())
    }
}

/// Typed outcome of a finite-horizon optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpcFailure {
    /// The objective became non-finite during the rollout.
    Diverged,
    /// The best finite candidate exceeded the configured cost limit.
    Infeasible,
}

/// Status returned by a control step. Failures are values, never panics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MpcStatus {
    /// No goal and current state have been supplied yet.
    Uninitialized,
    /// A finite candidate was accepted.
    Solved {
        /// Objective value of the accepted candidate.
        cost: f32,
        /// Number of projected-gradient iterations performed.
        iterations: usize,
    },
    /// The solve finished but no action may be applied.
    Failed {
        /// Reason the action was rejected.
        failure: MpcFailure,
        /// Best finite cost, or infinity when every candidate diverged.
        cost: f32,
        /// Number of iterations performed on the best candidate.
        iterations: usize,
    },
}

impl MpcStatus {
    /// Whether this status permits consuming [`MpcController::next_action`].
    pub fn is_success(self) -> bool {
        matches!(self, Self::Solved { .. })
    }

    /// Objective value attached to this status, when one was computed.
    pub fn cost(self) -> Option<f32> {
        match self {
            Self::Solved { cost, .. } | Self::Failed { cost, .. } => Some(cost),
            Self::Uninitialized => None,
        }
    }
}

/// Which kind of fixed target the controller is tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MpcGoalSource {
    /// No goal has been accepted.
    None,
    /// A joint-space goal was supplied directly.
    Joint,
    /// A joint target was derived from a tool-pose goal.
    Cartesian,
}

/// Explicit evidence counters for buffer reuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MpcReuseCounters {
    /// Buffer allocation events performed by setup and update calls.
    pub buffer_allocations: u64,
    /// Buffer resize events attempted on a control step; always zero.
    pub hot_path_allocations: u64,
    /// Starts that intentionally ignored the previous sequence.
    pub cold_solves: u64,
    /// Starts that reused a shifted previous sequence.
    pub warm_solves: u64,
    /// Horizon shifts performed after accepted actions.
    pub shifts: u64,
    /// Accepted candidate selections.
    pub accepted_candidates: u64,
}

/// Configuration for a fixed-target MPC controller.
#[derive(Clone, Debug, PartialEq)]
pub struct MpcConfig {
    /// Number of controlled future states; the plan has `horizon + 1` rows.
    pub horizon: usize,
    /// Maximum projected-gradient iterations per candidate.
    pub iterations: usize,
    /// Nominal step duration in seconds.
    pub dt: f32,
    /// Candidate step durations ranked on every solve.
    pub candidate_dts: Vec<f32>,
    /// Weight on distance to the fixed target.
    pub goal_weight: f32,
    /// Weight on finite-difference joint velocity.
    pub velocity_weight: f32,
    /// Weight on finite-difference joint acceleration.
    pub acceleration_weight: f32,
    /// Largest objective value that may be accepted.
    pub cost_limit: f32,
    /// Weight of the robot-vs-scene collision term in the owned optimizer.
    pub scene_collision_weight: f32,
    /// Weight of the robot self-collision term carried from the MPC config.
    pub self_collision_weight: f32,
}

impl Default for MpcConfig {
    fn default() -> Self {
        Self {
            horizon: 3,
            iterations: 50,
            dt: 0.1,
            candidate_dts: vec![0.05, 0.1, 0.2],
            goal_weight: 1.0,
            velocity_weight: 0.02,
            acceleration_weight: 0.001,
            cost_limit: f32::INFINITY,
            scene_collision_weight: 10_000.0,
            self_collision_weight: 100_000.0,
        }
    }
}

impl MpcConfig {
    fn validate(&self) -> Result<(), MpcError> {
        if self.horizon == 0 {
            return Err(MpcError::InvalidConfig("horizon must be positive"));
        }
        if self.iterations == 0 {
            return Err(MpcError::InvalidConfig("iterations must be positive"));
        }
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(MpcError::InvalidConfig("dt must be finite and positive"));
        }
        if self.candidate_dts.is_empty()
            || self
                .candidate_dts
                .iter()
                .any(|dt| !dt.is_finite() || *dt <= 0.0)
        {
            return Err(MpcError::InvalidConfig(
                "candidate_dts must be non-empty and finite positive",
            ));
        }
        if !self.goal_weight.is_finite()
            || self.goal_weight <= 0.0
            || !self.velocity_weight.is_finite()
            || self.velocity_weight < 0.0
            || !self.acceleration_weight.is_finite()
            || self.acceleration_weight < 0.0
        {
            return Err(MpcError::InvalidConfig(
                "weights must be finite and non-negative",
            ));
        }
        // An infinite limit is the normal "no limit" setting; NaN is not a limit.
        if self.cost_limit.is_nan() || (self.cost_limit.is_finite() && self.cost_limit <= 0.0) {
            return Err(MpcError::InvalidConfig(
                "cost_limit must be positive or infinite",
            ));
        }
        if !self.scene_collision_weight.is_finite()
            || self.scene_collision_weight < 0.0
            || !self.self_collision_weight.is_finite()
            || self.self_collision_weight < 0.0
        {
            return Err(MpcError::InvalidConfig(
                "collision weights must be finite and non-negative",
            ));
        }
        Ok(())
    }
}

/// A reusable fixed-target MPC controller.
///
/// One optimizer is created in `setup`; `optimize_next_action` and
/// `optimize_action_sequence` reuse every buffer and return Copy statuses.
pub struct MpcController {
    cfg: MpcConfig,
    trajopt: TrajOptSolver,
    dt_ratios: Vec<f32>,
    lower: Vec<f32>,
    upper: Vec<f32>,
    current: Vec<f32>,
    goal: Vec<f32>,
    goal_pose: Option<GoalToolPose>,
    goal_source: MpcGoalSource,
    plan: Vec<f32>,
    candidate_plans: Vec<f32>,
    candidate_costs: Vec<f32>,
    ranking: Vec<usize>,
    gradient: Vec<f32>,
    applied: Vec<f32>,
    has_current: bool,
    has_seed: bool,
    has_plan: bool,
    status: MpcStatus,
    accepted_candidate: Option<usize>,
    relative_target: Option<MpcRelativeTransformTarget>,
    graph_seed_warmup_requests: u64,
    graph_seed_update_requests: u64,
    counters: MpcReuseCounters,
}

impl MpcController {
    /// Constructs a controller and allocates every buffer it will ever need.
    ///
    /// The trajectory optimizer is created here exactly once and retained for
    /// the lifetime of the controller.
    pub fn setup(kinematics: Kinematics, cfg: MpcConfig) -> Result<Self, MpcError> {
        cfg.validate()?;
        let dof = kinematics.dof();
        if dof == 0 {
            return Err(MpcError::InvalidConfig("the model has no joints"));
        }
        let model = kinematics.model();
        let limits = model.joint_limits();
        let lower = limits.iter().map(|limit| limit.lower).collect::<Vec<_>>();
        let upper = limits.iter().map(|limit| limit.upper).collect::<Vec<_>>();
        if lower.len() != dof || upper.len() != dof {
            return Err(MpcError::InvalidConfig(
                "joint limit arrays do not match the model",
            ));
        }
        let trajopt_cfg = TrajOptConfig {
            collision_weight: cfg.scene_collision_weight,
            ..TrajOptConfig::default()
        };
        let trajopt = TrajOptSolver::new(kinematics, trajopt_cfg)
            .map_err(|_| MpcError::InvalidConfig("the trajectory optimizer could not be built"))?;

        let rows = cfg.horizon + 1;
        let plan_len = rows * dof;
        let candidates = cfg.candidate_dts.len();
        let mut counters = MpcReuseCounters::default();
        let dt_ratios = cfg
            .candidate_dts
            .iter()
            .map(|dt| *dt / cfg.dt)
            .collect::<Vec<_>>();
        counters.buffer_allocations += 1;
        let ranking = (0..candidates).collect::<Vec<_>>();
        counters.buffer_allocations += 1;

        Ok(Self {
            cfg,
            trajopt,
            dt_ratios,
            lower,
            upper,
            current: taken_buffer(dof, &mut counters),
            goal: taken_buffer(dof, &mut counters),
            goal_pose: None,
            goal_source: MpcGoalSource::None,
            plan: taken_buffer(plan_len, &mut counters),
            candidate_plans: taken_buffer(plan_len * candidates, &mut counters),
            candidate_costs: taken_buffer(candidates, &mut counters),
            ranking,
            gradient: taken_buffer(plan_len, &mut counters),
            applied: taken_buffer(dof, &mut counters),
            has_current: false,
            has_seed: false,
            has_plan: false,
            status: MpcStatus::Uninitialized,
            accepted_candidate: None,
            relative_target: None,
            graph_seed_warmup_requests: 0,
            graph_seed_update_requests: 0,
            counters,
        })
    }

    /// Number of joints in model order.
    pub fn dof(&self) -> usize {
        self.lower.len()
    }

    /// Active joint names in model order.
    pub fn joint_names(&self) -> &[String] {
        self.trajopt.joint_names()
    }

    /// Configured tool frame names in model order.
    pub fn tool_frames(&self) -> &[String] {
        self.trajopt.kinematics().tool_frames()
    }

    /// Configured robot-vs-scene collision weight.
    pub fn scene_collision_weight(&self) -> f32 {
        self.cfg.scene_collision_weight
    }

    /// Configured self-collision weight.
    pub fn self_collision_weight(&self) -> f32 {
        self.cfg.self_collision_weight
    }

    /// Nominal step duration used by the velocity and acceleration penalties.
    pub fn dt(&self) -> f32 {
        self.cfg.dt
    }

    /// Number of controlled future states; the plan has `horizon + 1` rows.
    pub fn horizon(&self) -> usize {
        self.cfg.horizon
    }

    /// Candidate step durations, in configuration order.
    pub fn candidate_dts(&self) -> &[f32] {
        &self.cfg.candidate_dts
    }

    /// Objective values of the candidates from the last solve.
    pub fn candidate_costs(&self) -> &[f32] {
        &self.candidate_costs
    }

    /// Candidate indices ordered from best to worst by finite cost.
    pub fn candidate_ranking(&self) -> &[usize] {
        &self.ranking
    }

    /// Index of the candidate whose plan was accepted, if any.
    pub fn accepted_candidate(&self) -> Option<usize> {
        self.accepted_candidate
    }

    /// Last step status.
    pub fn status(&self) -> MpcStatus {
        self.status
    }

    /// Active goal source.
    pub fn goal_source(&self) -> MpcGoalSource {
        self.goal_source
    }

    /// Explicit buffer-reuse counters.
    pub fn reuse_counters(&self) -> MpcReuseCounters {
        self.counters
    }

    /// Returns true when a goal and a measured state are available.
    pub fn is_initialized(&self) -> bool {
        self.has_current && self.goal_source != MpcGoalSource::None
    }

    /// Fixed joint target currently tracked by the controller.
    pub fn goal(&self) -> Option<&[f32]> {
        (self.goal_source != MpcGoalSource::None).then_some(self.goal.as_slice())
    }

    /// Validated relative-transform target retained for parity with Python MPC.
    ///
    /// The fixed-target controller does not evaluate relative-transform targets
    /// in its projected-gradient objective; callers can inspect this value and
    /// clear it with [`MpcController::reset`].
    pub fn tool_relative_transform_target(&self) -> Option<&MpcRelativeTransformTarget> {
        self.relative_target.as_ref()
    }

    /// Count of unsupported graph-seed warmup requests recorded on this controller.
    pub fn graph_seed_warmup_requests(&self) -> u64 {
        self.graph_seed_warmup_requests
    }

    /// Count of unsupported graph-seed goal update requests recorded on this controller.
    pub fn graph_seed_update_requests(&self) -> u64 {
        self.graph_seed_update_requests
    }

    /// Last measured state in model order.
    pub fn current_state(&self) -> Option<&[f32]> {
        self.has_current.then_some(self.current.as_slice())
    }

    /// Next action: the first predicted state after the measured state.
    pub fn next_action(&self) -> Option<&[f32]> {
        if self.has_plan && self.status.is_success() {
            let dof = self.dof();
            Some(&self.plan[dof..2 * dof])
        } else {
            None
        }
    }

    /// Full accepted plan, including the pinned measured state as row zero.
    pub fn action_sequence(&self) -> Option<&[f32]> {
        self.has_plan
            .then_some(self.plan.as_slice())
            .filter(|_| self.status.is_success())
    }

    /// Terminal row of the accepted plan.
    pub fn tail(&self) -> Option<&[f32]> {
        if self.has_plan && self.status.is_success() {
            let dof = self.dof();
            let rows = self.cfg.horizon + 1;
            Some(&self.plan[(rows - 1) * dof..rows * dof])
        } else {
            None
        }
    }

    /// Replaces the nominal dt and rescales every candidate in place.
    pub fn update_dt(&mut self, dt: f32) -> Result<(), MpcError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(MpcError::InvalidInput("dt must be finite and positive"));
        }
        self.cfg.dt = dt;
        for (candidate, ratio) in self.cfg.candidate_dts.iter_mut().zip(&self.dt_ratios) {
            *candidate = *ratio * dt;
        }
        self.rank_candidates();
        Ok(())
    }

    /// Accepts a fixed joint goal after validating it against joint limits.
    pub fn update_goal_joint_state(&mut self, goal: &JointState) -> Result<(), MpcError> {
        let values = read_single_state(goal, self.dof())?;
        self.check_goal_limits(&values)?;
        self.goal.copy_from_slice(&values);
        self.goal_pose = None;
        self.goal_source = MpcGoalSource::Joint;
        self.refresh_initialization();
        Ok(())
    }

    /// Accepts tool poses and converts them once into a fixed joint target.
    ///
    /// Conversion uses the single optimizer created in `setup`; the resulting
    /// joint target is reused unchanged by every subsequent control step.
    pub fn update_goal_tool_poses(&mut self, goal: &GoalToolPose) -> Result<(), MpcError> {
        if !self.has_current {
            return Err(MpcError::Uninitialized);
        }
        let current = self.current_joint_state()?;
        let values = self.convert_cartesian_goal(&current, goal)?;
        self.goal.copy_from_slice(&values);
        self.goal_pose = Some(goal.clone());
        self.goal_source = MpcGoalSource::Cartesian;
        self.refresh_initialization();
        Ok(())
    }

    /// Retains a validated relative tool-transform target without changing the
    /// fixed joint goal.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for invalid target data or a frame
    /// that is not a configured model tool frame.
    pub fn update_tool_relative_transform_target(
        &mut self,
        target: &MpcRelativeTransformTarget,
    ) -> Result<(), MpcError> {
        target.validate()?;
        let model_frames = self.trajopt.kinematics().tool_frames();
        for frame in &target.tool_frames {
            if !model_frames.iter().any(|candidate| candidate == frame) {
                return Err(MpcError::InvalidInput(
                    "relative target tool frame is not a configured model tool frame",
                ));
            }
        }
        self.relative_target = Some(target.clone());
        Ok(())
    }

    /// Replaces the warm-start seed with the goal configuration repeated over
    /// the horizon.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::Uninitialized`] when no measured state is stored and
    /// [`MpcError::InvalidInput`] or [`MpcError::StateLimitViolation`] for a
    /// malformed or out-of-limit goal state.
    pub fn update_seed_trajectory_from_goal_state(
        &mut self,
        goal_state: &JointState,
    ) -> Result<(), MpcError> {
        if !self.has_current {
            return Err(MpcError::Uninitialized);
        }
        let values = read_single_state(goal_state, self.dof())?;
        self.check_state_limits(&values)?;
        let dof = self.dof();
        let rows = self.cfg.horizon + 1;
        for row in 0..rows {
            let to = row * dof;
            self.plan[to..to + dof].copy_from_slice(&values);
        }
        self.accepted_candidate = None;
        self.has_seed = true;
        self.has_plan = true;
        self.status = MpcStatus::Uninitialized;
        Ok(())
    }

    /// Warms the graph-seed pipeline used when Cartesian goals change.
    ///
    /// This controller has no graph-seed pipeline; the call is recorded and
    /// reported as [`MpcError::GraphSeedUnsupported`] without claiming effects.
    pub fn warmup_graph_seed(&mut self, num_warmup_iterations: usize) -> Result<(), MpcError> {
        self.graph_seed_warmup_requests += 1;
        if num_warmup_iterations == 0 {
            return Err(MpcError::InvalidInput(
                "num_warmup_iterations must be positive",
            ));
        }
        Err(MpcError::GraphSeedUnsupported(
            "graph-seed warmup is not implemented by the stage-1 Rust MpcController",
        ))
    }

    /// Updates a Cartesian goal together with a graph/RRT MPC seed.
    ///
    /// The stage-1 Rust controller has no graph planner or B-spline seed
    /// fitter, so this records the request and returns
    /// [`MpcError::GraphSeedUnsupported`] without reporting a seed.
    pub fn update_goal_tool_poses_with_graph_seed(
        &mut self,
        goal: &GoalToolPose,
        current_state: Option<&JointState>,
        use_joint_goal: bool,
    ) -> Result<bool, MpcError> {
        let _ = (goal, current_state, use_joint_goal);
        self.graph_seed_update_requests += 1;
        Err(MpcError::GraphSeedUnsupported(
            "graph-seeded goal updates are not implemented by the stage-1 Rust MpcController",
        ))
    }

    /// Builds a finite, joint-limit-bounded safe deceleration trajectory.
    ///
    /// The output has shape `[1, horizon, dof]` and starts at `current_state`.
    /// A zero velocity, a disabled deceleration request, or a false failed-mask
    /// entry produces a bounded hold trajectory.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for malformed state, mask, time, or
    /// profile inputs.
    pub fn prepare_safe_deceleration_trajectory(
        &self,
        current_state: &JointState,
        failed_mask: &[bool],
        deceleration_time: Option<f32>,
        deceleration_profile: Option<&str>,
        max_deceleration_time: f32,
    ) -> Result<Tensor, MpcError> {
        let dof = self.dof();
        if failed_mask.len() != 1 {
            return Err(MpcError::InvalidInput(
                "failed_mask must have one entry for the single-batch MPC controller",
            ));
        }
        if !max_deceleration_time.is_finite() || max_deceleration_time <= 0.0 {
            return Err(MpcError::InvalidInput(
                "max_deceleration_time must be finite and positive",
            ));
        }
        let profile = deceleration_profile.unwrap_or("exponential");
        if profile != "exponential" {
            return Err(MpcError::InvalidInput(
                "deceleration_profile must be exponential",
            ));
        }
        let position_tensor = current_state.position();
        let shape = position_tensor.shape();
        let values = match shape {
            [width] if *width == dof => position_tensor.data().to_vec(),
            _ => read_single_state(current_state, dof)?,
        };
        if values.iter().any(|value| !value.is_finite()) {
            return Err(MpcError::InvalidInput("state values must be finite"));
        }
        if values
            .iter()
            .enumerate()
            .any(|(index, value)| *value < self.lower[index] || *value > self.upper[index])
        {
            return Err(MpcError::InvalidInput(
                "state values must be inside the joint limits",
            ));
        }
        let requested_time = match deceleration_time {
            Some(value) if !value.is_finite() || value <= 0.0 => {
                return Err(MpcError::InvalidInput(
                    "deceleration_time must be finite and positive",
                ));
            }
            Some(value) => Some(value.min(max_deceleration_time)),
            None => None,
        };
        let velocity = match current_state.velocity() {
            Some(tensor) => {
                if tensor.shape() != shape || tensor.data().len() != values.len() {
                    return Err(MpcError::InvalidInput(
                        "current state velocity shape does not match position",
                    ));
                }
                if tensor.data().iter().any(|value| !value.is_finite()) {
                    return Err(MpcError::InvalidInput(
                        "current state velocity must be finite",
                    ));
                }
                tensor.data().iter().take(dof).copied().collect::<Vec<_>>()
            }
            None => vec![0.0; dof],
        };
        let moving = velocity.iter().any(|value| value.abs() > 1.0e-6);
        let active = failed_mask[0] && moving;
        let duration = if active {
            requested_time
                .unwrap_or(self.cfg.dt * self.cfg.horizon as f32)
                .min(max_deceleration_time)
        } else {
            0.0
        };
        let horizon = self.cfg.horizon;
        let mut output = Vec::with_capacity(horizon * dof);
        for step in 1..=horizon {
            let progress = step as f32 / horizon as f32;
            let decay = if duration > 0.0 {
                (1.0 - (-3.0 * progress).exp()) / 3.0
            } else {
                0.0
            };
            for joint in 0..dof {
                let value = values[joint] + velocity[joint] * duration * decay;
                output.push(value.clamp(self.lower[joint], self.upper[joint]));
            }
        }
        Tensor::new(&[1, horizon, dof], output)
            .map_err(|_| MpcError::InvalidInput("deceleration trajectory layout is invalid"))
    }

    /// Sets the Cartesian goal to the current state's forward-kinematics tool
    /// poses.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::Uninitialized`] before a measured state is stored,
    /// or an input error for a malformed state or failed forward kinematics.
    pub fn set_default_goal_from_current_state(
        &mut self,
        current_state: &JointState,
    ) -> Result<(), MpcError> {
        if !self.has_current {
            return Err(MpcError::Uninitialized);
        }
        let values = read_single_state(current_state, self.dof())?;
        self.check_state_limits(&values)?;
        let state = JointState::from_position(
            Tensor::new(&[1, self.dof()], values)
                .map_err(|_| MpcError::InvalidInput("state layout is invalid"))?,
            None,
        )
        .map_err(|_| MpcError::InvalidInput("state is invalid"))?;
        let goal = {
            let kinematics = self.trajopt.kinematics();
            let kinematics_state = kinematics
                .forward(&state)
                .map_err(|_| MpcError::InvalidInput("forward kinematics failed"))?;
            kinematics_state
                .tool_poses()
                .as_goal()
                .map_err(|_| MpcError::InvalidInput("tool poses cannot form a goal"))?
        };
        self.update_goal_tool_poses(&goal)
    }

    /// Resets the measured state and plan for a new control episode while
    /// keeping the active goal and allocated buffers.
    ///
    /// # Errors
    ///
    /// Returns an input error for a malformed state or a state outside the
    /// joint limits.
    pub fn reset_robot(&mut self, current_state: &JointState) -> Result<(), MpcError> {
        let values = read_single_state(current_state, self.dof())?;
        self.check_state_limits(&values)?;
        self.current.copy_from_slice(&values);
        self.has_current = true;
        self.has_seed = false;
        self.accepted_candidate = None;
        self.reset_horizon();
        self.refresh_initialization();
        Ok(())
    }

    /// Resets the selected robot slots, validating their indices.
    ///
    /// The fixed-target controller has one batch slot, index `0`.
    ///
    /// # Errors
    ///
    /// Returns [`MpcError::InvalidInput`] for an out-of-range robot index or
    /// invalid state.
    pub fn reset_robot_id(
        &mut self,
        current_state: &JointState,
        robot_ids: &[usize],
    ) -> Result<(), MpcError> {
        for index in robot_ids {
            if *index >= 1 {
                return Err(MpcError::InvalidInput(
                    "robot_ids contains an index outside the single-batch controller",
                ));
            }
        }
        if robot_ids.is_empty() {
            return Ok(());
        }
        self.reset_robot(current_state)
    }

    /// Updates the measured state and refreshes a Cartesian joint target.
    pub fn update_current_state(&mut self, state: &JointState) -> Result<(), MpcError> {
        let values = read_single_state(state, self.dof())?;
        self.check_state_limits(&values)?;
        if self.goal_source == MpcGoalSource::Cartesian
            && let Some(pose) = self.goal_pose.clone()
        {
            let converted = self.convert_cartesian_goal(state, &pose)?;
            self.goal.copy_from_slice(&converted);
        }
        self.current.copy_from_slice(&values);
        self.has_current = true;
        self.refresh_initialization();
        Ok(())
    }

    /// Replaces the warm-start seed; a single row is repeated over the horizon.
    pub fn update_seed_trajectory(&mut self, seed: &JointState) -> Result<(), MpcError> {
        let dof = self.dof();
        let rows = self.cfg.horizon + 1;
        let (values, seed_rows) = read_state_rows(seed, dof)?;
        if seed_rows != 1 && seed_rows != rows {
            return Err(MpcError::InvalidInput(
                "seed must have either one row or horizon + 1 rows",
            ));
        }
        self.check_state_limits(&values)?;
        for row in 0..rows {
            let source = if seed_rows == 1 { 0 } else { row };
            let from = source * dof;
            let to = row * dof;
            self.plan[to..to + dof].copy_from_slice(&values[from..from + dof]);
        }
        self.has_seed = true;
        self.has_plan = true;
        self.status = MpcStatus::Uninitialized;
        Ok(())
    }

    /// Solves from the measured state, deliberately ignoring the previous plan.
    pub fn cold_start_solve(&mut self, state: &JointState) -> Result<MpcStatus, MpcError> {
        self.update_current_state(state)?;
        self.reset_horizon();
        self.counters.cold_solves += 1;
        self.optimize_action_sequence()
    }

    /// Shifts the previous plan, updates the state, and solves from that seed.
    pub fn warm_start_solve(&mut self, state: &JointState) -> Result<MpcStatus, MpcError> {
        self.update_current_state(state)?;
        if self.has_plan {
            self.shift()?;
        } else {
            let dof = self.dof();
            self.plan[..dof].copy_from_slice(&self.current);
        }
        self.counters.warm_solves += 1;
        self.optimize_action_sequence()
    }

    /// Optimizes all candidate horizons and ranks them without applying an action.
    pub fn optimize_action_sequence(&mut self) -> Result<MpcStatus, MpcError> {
        if !self.is_initialized() {
            return Err(MpcError::Uninitialized);
        }
        let dof = self.dof();
        let rows = self.cfg.horizon + 1;
        if !self.has_plan {
            self.reset_horizon();
        }
        self.plan[..dof].copy_from_slice(&self.current);
        let mut diverged = false;
        let mut best_cost = f32::INFINITY;
        let mut best_iterations = 0;
        for (candidate, dt) in self.cfg.candidate_dts.iter().copied().enumerate() {
            let start = candidate * rows * dof;
            let end = start + rows * dof;
            self.candidate_plans[start..end].copy_from_slice(&self.plan[..rows * dof]);
            let spent = optimize_horizon(
                &mut self.candidate_plans[start..end],
                dof,
                rows,
                dt,
                &HorizonLimits {
                    goal: &self.goal,
                    lower: &self.lower,
                    upper: &self.upper,
                    cfg: &self.cfg,
                },
                &mut self.gradient,
            );
            let cost = trajectory_cost(
                &self.candidate_plans[start..end],
                dof,
                rows,
                dt,
                &self.goal,
                &self.cfg,
            );
            if cost.is_finite() {
                if cost < best_cost {
                    best_cost = cost;
                    best_iterations = spent;
                }
            } else {
                diverged = true;
            }
            self.candidate_costs[candidate] = cost;
        }
        self.rank_candidates();
        let chosen = self
            .ranking
            .first()
            .copied()
            .filter(|index| self.candidate_costs[*index].is_finite());
        let Some(chosen) = chosen else {
            self.has_plan = false;
            self.status = MpcStatus::Failed {
                failure: MpcFailure::Diverged,
                cost: f32::INFINITY,
                iterations: 0,
            };
            return Ok(self.status);
        };
        self.accept_candidate(chosen)?;
        if diverged {
            // A finite winner is still usable, but record that another candidate
            // produced a non-finite objective so callers can audit the solve.
            self.status = MpcStatus::Failed {
                failure: MpcFailure::Diverged,
                cost: self.candidate_costs[chosen],
                iterations: best_iterations,
            };
            self.has_plan = false;
            return Ok(self.status);
        }
        if best_cost > self.cfg.cost_limit {
            self.status = MpcStatus::Failed {
                failure: MpcFailure::Infeasible,
                cost: best_cost,
                iterations: best_iterations,
            };
            self.has_plan = false;
            return Ok(self.status);
        }
        self.status = MpcStatus::Solved {
            cost: best_cost,
            iterations: best_iterations,
        };
        Ok(self.status)
    }

    /// Optimizes the sequence and applies the first predicted state as the action.
    ///
    /// This is the `step()` used by reactive control loops. All buffers are
    /// preallocated: success returns a Copy status and allocates nothing.
    pub fn optimize_next_action(&mut self) -> Result<MpcStatus, MpcError> {
        let status = self.optimize_action_sequence()?;
        if status.is_success() {
            let dof = self.dof();
            self.applied.copy_from_slice(&self.plan[dof..2 * dof]);
            self.shift()?;
        }
        Ok(status)
    }

    /// Alias for [`MpcController::optimize_next_action`].
    pub fn step(&mut self) -> Result<MpcStatus, MpcError> {
        self.optimize_next_action()
    }

    /// Last action returned by `step`, in model order.
    pub fn applied_action(&self) -> Option<&[f32]> {
        (self.has_plan && self.status.is_success()).then_some(self.applied.as_slice())
    }

    /// Copies a ranked candidate into the active plan.
    pub fn accept_candidate(&mut self, index: usize) -> Result<usize, MpcError> {
        if index >= self.candidate_costs.len() || !self.candidate_costs[index].is_finite() {
            return Err(MpcError::InvalidInput("candidate index is unavailable"));
        }
        let dof = self.dof();
        let rows = self.cfg.horizon + 1;
        let start = index * rows * dof;
        self.plan[..rows * dof].copy_from_slice(&self.candidate_plans[start..start + rows * dof]);
        self.accepted_candidate = Some(index);
        self.has_plan = true;
        self.counters.accepted_candidates += 1;
        Ok(index)
    }

    /// Accepts the best candidate from the last ranking.
    pub fn accept_best_candidate(&mut self) -> Result<usize, MpcError> {
        let index = *self
            .ranking
            .first()
            .ok_or(MpcError::InvalidInput("no candidates are configured"))?;
        self.accept_candidate(index)
    }

    /// Sorts candidate indices by finite cost, preserving order on ties.
    pub fn rank_candidates(&mut self) {
        for i in 1..self.ranking.len() {
            let candidate = self.ranking[i];
            let cost = self.candidate_costs[candidate];
            let mut j = i;
            while j > 0 {
                let previous = self.ranking[j - 1];
                let previous_cost = self.candidate_costs[previous];
                let previous_better =
                    previous_cost <= cost || (!previous_cost.is_finite() && !cost.is_finite());
                if previous_better {
                    break;
                }
                self.ranking[j] = previous;
                j -= 1;
            }
            self.ranking[j] = candidate;
        }
    }

    /// Shifts the accepted plan by one step and repeats its terminal row.
    pub fn shift(&mut self) -> Result<(), MpcError> {
        if !self.has_plan {
            return Err(MpcError::Uninitialized);
        }
        let dof = self.dof();
        let rows = self.cfg.horizon + 1;
        for row in 0..rows - 1 {
            let from = (row + 1) * dof;
            let to = row * dof;
            self.plan.copy_within(from..from + dof, to);
        }
        self.counters.shifts += 1;
        Ok(())
    }

    /// Clears all state, goals, and plans while retaining allocated buffers.
    pub fn reset(&mut self) {
        self.current.fill(0.0);
        self.goal.fill(0.0);
        self.plan.fill(0.0);
        self.candidate_plans.fill(0.0);
        self.candidate_costs.fill(0.0);
        self.accepted_candidate = None;
        self.goal_pose = None;
        self.relative_target = None;
        self.goal_source = MpcGoalSource::None;
        self.has_current = false;
        self.has_seed = false;
        self.has_plan = false;
        self.status = MpcStatus::Uninitialized;
        self.rank_candidates();
    }

    /// Discards a Cartesian target; a joint goal remains active if one was set.
    pub fn reset_cartesian(&mut self) {
        self.goal_pose = None;
        if self.goal_source == MpcGoalSource::Cartesian {
            self.goal.fill(0.0);
            self.goal_source = MpcGoalSource::None;
            self.has_plan = false;
            self.status = MpcStatus::Uninitialized;
        }
    }

    fn refresh_initialization(&mut self) {
        self.status = MpcStatus::Uninitialized;
    }

    fn reset_horizon(&mut self) {
        let dof = self.dof();
        for row in 0..self.cfg.horizon + 1 {
            let to = row * dof;
            self.plan[to..to + dof].copy_from_slice(&self.current);
        }
        self.has_plan = true;
    }

    fn current_joint_state(&self) -> Result<JointState, MpcError> {
        let tensor = Tensor::new(&[1, self.dof()], self.current.clone())
            .map_err(|_| MpcError::InvalidInput("current state layout is invalid"))?;
        JointState::from_position(tensor, None)
            .map_err(|_| MpcError::InvalidInput("current state is invalid"))
    }

    fn convert_cartesian_goal(
        &mut self,
        current: &JointState,
        goal: &GoalToolPose,
    ) -> Result<Vec<f32>, MpcError> {
        let result = self
            .trajopt
            .solve_pose(current, goal)
            .map_err(|error| MpcError::CartesianGoal(error.to_string()))?;
        if !result.is_success() {
            return Err(MpcError::CartesianGoal(
                "the trajectory optimizer found no pose solution".to_owned(),
            ));
        }
        let positions = result
            .positions()
            .ok_or_else(|| MpcError::CartesianGoal("the solution has no positions".to_owned()))?;
        let shape = positions.shape();
        if shape.len() != 3 || shape[2] != self.dof() || shape[1] == 0 {
            return Err(MpcError::CartesianGoal(
                "the solution has an unexpected shape".to_owned(),
            ));
        }
        let offset = (shape[1] - 1) * self.dof();
        let values = positions.data()[offset..offset + self.dof()].to_vec();
        self.check_goal_limits(&values)?;
        Ok(values)
    }

    fn check_goal_limits(&self, values: &[f32]) -> Result<(), MpcError> {
        let dof = self.lower.len();
        for (offset, value) in values.iter().copied().enumerate() {
            let index = offset % dof;
            if !value.is_finite() {
                return Err(MpcError::InvalidInput("goal values must be finite"));
            }
            if value < self.lower[index] || value > self.upper[index] {
                return Err(MpcError::GoalLimitViolation {
                    index,
                    value,
                    lower: self.lower[index],
                    upper: self.upper[index],
                });
            }
        }
        Ok(())
    }

    fn check_state_limits(&self, values: &[f32]) -> Result<(), MpcError> {
        let dof = self.lower.len();
        for (offset, value) in values.iter().copied().enumerate() {
            let index = offset % dof;
            if !value.is_finite() {
                return Err(MpcError::InvalidInput("state values must be finite"));
            }
            if value < self.lower[index] || value > self.upper[index] {
                return Err(MpcError::StateLimitViolation {
                    index,
                    value,
                    lower: self.lower[index],
                    upper: self.upper[index],
                });
            }
        }
        Ok(())
    }
}

fn taken_buffer(len: usize, counters: &mut MpcReuseCounters) -> Vec<f32> {
    counters.buffer_allocations += 1;
    vec![0.0; len]
}

fn read_single_state(state: &JointState, dof: usize) -> Result<Vec<f32>, MpcError> {
    let (values, rows) = read_state_rows(state, dof)?;
    if rows != 1 {
        return Err(MpcError::InvalidInput("expected exactly one state row"));
    }
    Ok(values)
}

fn read_state_rows(state: &JointState, dof: usize) -> Result<(Vec<f32>, usize), MpcError> {
    let tensor = state.position();
    let shape = tensor.shape();
    let (rows, columns) = match shape {
        [batch, width] => (*batch, *width),
        [batch, horizon, width] => (*batch * *horizon, *width),
        _ => return Err(MpcError::InvalidInput("unsupported state shape")),
    };
    if columns != dof || rows == 0 || tensor.data().len() != rows * dof {
        return Err(MpcError::InvalidInput(
            "state shape does not match the model",
        ));
    }
    let values = tensor.data().to_vec();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(MpcError::InvalidInput("state values must be finite"));
    }
    Ok((values, rows))
}
/// Goal and joint bounds for one MPC horizon optimization.
struct HorizonLimits<'a> {
    goal: &'a [f32],
    lower: &'a [f32],
    upper: &'a [f32],
    cfg: &'a MpcConfig,
}

fn optimize_horizon(
    plan: &mut [f32],
    dof: usize,
    rows: usize,
    dt: f32,
    limits: &HorizonLimits<'_>,
    gradient: &mut [f32],
) -> usize {
    let cfg = limits.cfg;
    let inv_dt = 1.0 / dt;
    let inv_dt2 = inv_dt * inv_dt;
    let step = 1.0
        / (2.0 * cfg.goal_weight
            + 8.0 * cfg.velocity_weight * inv_dt2
            + 32.0 * cfg.acceleration_weight * inv_dt2 * inv_dt2);

    for iteration in 0..cfg.iterations {
        gradient.fill(0.0);
        for row in 1..rows {
            let current = row * dof;
            let previous = (row - 1) * dof;
            for joint in 0..dof {
                let value = plan[current + joint];
                let delta_v = (value - plan[previous + joint]) * inv_dt;
                gradient[current + joint] += 2.0 * cfg.goal_weight * (value - limits.goal[joint])
                    + 2.0 * cfg.velocity_weight * delta_v * inv_dt;
                gradient[previous + joint] -= 2.0 * cfg.velocity_weight * delta_v * inv_dt;
                if row >= 2 {
                    let before = (row - 2) * dof;
                    let acceleration =
                        (value - 2.0 * plan[previous + joint] + plan[before + joint]) * inv_dt2;
                    let coefficient = 2.0 * cfg.acceleration_weight * inv_dt2;
                    gradient[current + joint] += coefficient * acceleration;
                    gradient[previous + joint] -= 2.0 * coefficient * acceleration;
                    gradient[before + joint] += coefficient * acceleration;
                }
            }
        }
        let mut max_change = 0.0_f32;
        for row in 1..rows {
            for joint in 0..dof {
                let index = row * dof + joint;
                let candidate = (plan[index] - step * gradient[index])
                    .clamp(limits.lower[joint], limits.upper[joint]);
                max_change = max_change.max((candidate - plan[index]).abs());
                plan[index] = candidate;
            }
        }
        if !max_change.is_finite() || max_change <= 1.0e-6 {
            return iteration + 1;
        }
    }
    cfg.iterations
}

fn trajectory_cost(
    plan: &[f32],
    dof: usize,
    rows: usize,
    dt: f32,
    goal: &[f32],
    cfg: &MpcConfig,
) -> f32 {
    let inv_dt = 1.0 / dt;
    let inv_dt2 = inv_dt * inv_dt;
    let mut cost = 0.0_f32;
    for row in 1..rows {
        let current = row * dof;
        let previous = (row - 1) * dof;
        for joint in 0..dof {
            let goal_error = plan[current + joint] - goal[joint];
            cost += cfg.goal_weight * goal_error * goal_error;
            let velocity = (plan[current + joint] - plan[previous + joint]) * inv_dt;
            cost += cfg.velocity_weight * velocity * velocity;
            if row >= 2 {
                let before = (row - 2) * dof;
                let acceleration = (plan[current + joint] - 2.0 * plan[previous + joint]
                    + plan[before + joint])
                    * inv_dt2;
                cost += cfg.acceleration_weight * acceleration * acceleration;
            }
        }
    }
    cost
}
