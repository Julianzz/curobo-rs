// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Joint-space and Cartesian trajectory optimization built on the shared cost,
//! kinematics, collision, and trajectory ports.
//!
//! The solver is constructed once and reused. It owns one IK solver for
//! Cartesian endpoint seeding, one c-space cost, one tool-pose cost, and one
//! reusable scene-collision query. Iteration budgets follow
//! `docs/reference/api_overview.rst`: 100 initial iterations, a 25-iteration
//! finetune stage, and two outer iterations for pose and joint-space plans.
//! Python oracle comparison is a G3-blocked gate; the golden tests here are
//! deterministic analytical fixtures only.

use curobo_collision::Scene;
use curobo_cost::{
    Bounds, CSpaceCostCfg, CSpaceCostType, CostError, CostOutput, JointLimits, PositionCSpaceCost,
    PositionCSpaceInputs, PositionCSpaceWorkspace, SceneCollisionCost, SceneCollisionCostCfg,
    ToolPoseCost, ToolPoseCostCfg, ToolPoseCriteria, ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
};
use curobo_kinematics::{Kinematics, KinematicsState, KinematicsWorkspace};
use curobo_trajectory::{
    InterpolationPlan, InterpolationRequest, InterpolationWorkspace, JointStateBuffer,
    interpolate_into,
};
use curobo_types::{
    GoalToolPose, JointState, Pose, ShapeError, SplineTrajectory, Tensor, TrajectoryTiming,
    TypeError, UniformTiming,
};
use std::sync::Arc;

use crate::{IkSolver, IkSolverCfg, LinkInertialUpdate};

impl From<ShapeError> for TrajOptError {
    fn from(error: ShapeError) -> Self {
        Self::Trajectory(format!("{error:?}"))
    }
}

impl From<TypeError> for TrajOptError {
    fn from(error: TypeError) -> Self {
        Self::Kinematics(format!("{error:?}"))
    }
}

impl From<CostError> for TrajOptError {
    fn from(error: CostError) -> Self {
        Self::Cost(format!("{error:?}"))
    }
}

/// Typed failures of trajectory optimization and result consumption.
#[derive(Clone, Debug, PartialEq)]
pub enum TrajOptError {
    /// A configuration value is outside its supported range.
    InvalidConfig(&'static str),
    /// A caller-supplied state or goal is malformed.
    InvalidInput(&'static str),
    /// A shared cost term rejected its input.
    Cost(String),
    /// The owned IK endpoint seeder failed.
    Ik(String),
    /// Forward kinematics rejected a seed.
    Kinematics(String),
    /// Spline construction or dense interpolation failed.
    Trajectory(String),
    /// A failed or no-solution result was consumed as a trajectory.
    UnsuccessfulResult {
        /// Cost reported by the failed result.
        cost: f32,
        /// Why the result failed.
        reason: String,
    },
    /// A result with trailing padding was consumed without trimming.
    PaddedResult {
        /// Number of meaningful states.
        valid_steps: usize,
        /// Number of allocated states.
        total_steps: usize,
    },
}

/// Deterministic cost breakdown of one candidate seed path.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedEvaluation {
    /// Total weighted cost of the seed.
    pub cost: f32,
    /// Tool-pose term of the seed.
    pub pose_cost: f32,
    /// Joint-space bound and target term of the seed.
    pub cspace_cost: f32,
    /// Scene-collision term of the seed.
    pub collision_cost: f32,
    /// Maximum position residual over links and states.
    pub position_error: f32,
    /// Maximum rotation residual over links and states.
    pub rotation_error: f32,
    /// Physical duration of the seed path.
    pub duration: f32,
}

/// Budgets and weights of a reusable trajectory optimizer.
#[derive(Clone, Debug, PartialEq)]
pub struct TrajOptConfig {
    /// Cap of the initial descent stage; Python `initial_max_iters` default.
    pub initial_max_iters: usize,
    /// Cap of the finetune stage; Python `finetune_max_iters` default.
    pub finetune_max_iters: usize,
    /// Number of plan attempts; Python `outer_iterations` default for pose and joint-space plans.
    pub outer_iterations: usize,
    /// Number of dense samples in a control path, including both endpoints.
    pub trajectory_steps: usize,
    /// Nominal seconds between spline knots.
    pub knot_dt: f32,
    /// Largest time step allowed when interpolating the result.
    pub max_dt: f32,
    /// Weight of joint-limit and target attraction terms.
    pub cspace_weight: f32,
    /// Weight of position and rotation pose residuals.
    pub pose_weight: f32,
    /// Weight of the scene-collision activation penalty.
    pub collision_weight: f32,
    /// Activation distance used to decide that a margin is infeasible.
    pub collision_margin: f32,
    /// Improvement below which a descent stage is considered converged.
    pub cost_tolerance: f32,
}

impl Default for TrajOptConfig {
    fn default() -> Self {
        Self {
            initial_max_iters: 100,
            finetune_max_iters: 25,
            outer_iterations: 2,
            trajectory_steps: 16,
            knot_dt: 0.1,
            max_dt: 0.05,
            cspace_weight: 1.0,
            pose_weight: 10.0,
            collision_weight: 5.0,
            collision_margin: 0.01,
            cost_tolerance: 1.0e-6,
        }
    }
}

/// One completed trajectory-optimization result.
///
/// A successful result owns its dense states, spline controls, and physical
/// timing. Failed and padded results deliberately carry no positions so that
/// consumption is a typed error instead of an empty trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct TrajOptResult {
    success: bool,
    cost: f32,
    duration: f32,
    valid_steps: usize,
    total_steps: usize,
    dt: f32,
    iterations: usize,
    knot_dt: f32,
    joint_names: Vec<String>,
    positions: Option<Tensor>,
    control_points: Option<Tensor>,
    reason: Option<String>,
}

impl TrajOptResult {
    /// Build a no-solution result for an infeasible request.
    pub fn no_solution(reason: impl Into<String>) -> Self {
        Self {
            success: false,
            cost: f32::INFINITY,
            duration: 0.0,
            valid_steps: 0,
            total_steps: 0,
            dt: 0.0,
            iterations: 0,
            knot_dt: 0.0,
            joint_names: Vec::new(),
            positions: None,
            control_points: None,
            reason: Some(reason.into()),
        }
    }

    /// Build a padded result for testing guarded consumption.
    pub fn padded(valid_steps: usize, total_steps: usize) -> Self {
        Self {
            success: true,
            cost: 0.0,
            duration: 0.0,
            valid_steps,
            total_steps,
            dt: 0.0,
            iterations: 0,
            knot_dt: 0.0,
            joint_names: Vec::new(),
            positions: None,
            control_points: None,
            reason: None,
        }
    }

    /// Whether optimization found a feasible trajectory.
    pub const fn is_success(&self) -> bool {
        self.success
    }

    /// Final weighted objective value.
    pub const fn cost(&self) -> f32 {
        self.cost
    }

    /// Physical trajectory duration in seconds.
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    /// Number of meaningful dense states.
    pub const fn valid_steps(&self) -> usize {
        self.valid_steps
    }

    /// Number of allocated dense states.
    pub const fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// Uniform time step between dense states.
    pub const fn dt(&self) -> f32 {
        self.dt
    }

    /// Number of descent iterations performed before convergence.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Nominal seconds between spline knots.
    pub const fn knot_dt(&self) -> f32 {
        self.knot_dt
    }

    /// Joint names of the dense states.
    pub fn joint_names(&self) -> &[String] {
        &self.joint_names
    }

    /// Why optimization failed, when it did.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Dense positions `[1, N, D]` of a successful, unpadded result.
    pub fn positions(&self) -> Option<&Tensor> {
        self.positions.as_ref()
    }

    /// Spline controls `[1, C, D]` used to rebuild the interpolated path.
    pub fn control_points(&self) -> Option<&Tensor> {
        self.control_points.as_ref()
    }

    /// Convert a successful, unpadded result into a joint state.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::UnsuccessfulResult`] for failed results and
    /// [`TrajOptError::PaddedResult`] when trailing states are still present.
    pub fn interpolated_trajectory(&self) -> Result<JointState, TrajOptError> {
        self.require_consumable()?;
        let positions = self
            .positions
            .as_ref()
            .ok_or(TrajOptError::InvalidInput("result has no dense states"))?;
        let state = JointState::from_position(positions.clone(), Some(self.joint_names.clone()))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        Ok(state)
    }

    /// Reject failed or padded results before any trajectory is consumed.
    pub fn require_consumable(&self) -> Result<(), TrajOptError> {
        if !self.success {
            return Err(TrajOptError::UnsuccessfulResult {
                cost: self.cost,
                reason: self
                    .reason
                    .clone()
                    .unwrap_or_else(|| "unspecified failure".to_owned()),
            });
        }
        if self.valid_steps < self.total_steps {
            return Err(TrajOptError::PaddedResult {
                valid_steps: self.valid_steps,
                total_steps: self.total_steps,
            });
        }
        Ok(())
    }
}

/// Caller-owned scalar outputs of one in-place trajectory solve.
pub struct TrajOptScratch<'a> {
    /// Dense sample interval in seconds.
    pub dt: &'a mut f32,
    /// Final trajectory cost.
    pub cost: &'a mut f32,
    /// Physical trajectory duration in seconds.
    pub duration: &'a mut f32,
    /// Number of descent iterations performed.
    pub iterations: &'a mut usize,
}

struct TrajOptWorkspace {
    controls: Tensor,
    buffer: JointStateBuffer,
    dense_state: JointState,
    fk_state: KinematicsState,
    fk_workspace: KinematicsWorkspace,
    spline: SplineTrajectory,
    interpolation: InterpolationWorkspace,
    cspace: CostOutput,
    scene: CostOutput,
    cspace_defaults: PositionCSpaceWorkspace,
}

/// Reusable joint-space and Cartesian trajectory optimizer.
pub struct TrajOptSolver {
    kinematics: Kinematics,
    cfg: TrajOptConfig,
    cspace: PositionCSpaceCost,
    pose_cost: ToolPoseCost,
    scene_collision: SceneCollisionCost,
    scene: Option<Arc<Scene>>,
    lower: Vec<f32>,
    upper: Vec<f32>,
    ik: IkSolver,
    last_problem_batch_size: usize,
    workspace: TrajOptWorkspace,
}

impl TrajOptSolver {
    /// Build a solver and all reusable cost buffers for one robot model.
    ///
    /// # Errors
    ///
    /// Returns a typed error for an invalid budget, a malformed limit, or a
    /// cost or IK construction failure.
    pub fn new(kinematics: Kinematics, cfg: TrajOptConfig) -> Result<Self, TrajOptError> {
        if cfg.initial_max_iters == 0 || cfg.finetune_max_iters == 0 || cfg.outer_iterations == 0 {
            return Err(TrajOptError::InvalidConfig(
                "iteration budgets must be positive",
            ));
        }
        if cfg.trajectory_steps < 4 {
            return Err(TrajOptError::InvalidConfig(
                "trajectory_steps must be at least 4 for a cubic spline",
            ));
        }
        if !cfg.knot_dt.is_finite()
            || cfg.knot_dt <= 0.0
            || !cfg.max_dt.is_finite()
            || cfg.max_dt <= 0.0
            || !cfg.cost_tolerance.is_finite()
            || cfg.cost_tolerance < 0.0
        {
            return Err(TrajOptError::InvalidConfig(
                "times and tolerance must be finite and positive",
            ));
        }
        let limits = kinematics.model().joint_limits();
        if limits.is_empty() {
            return Err(TrajOptError::InvalidInput("the model has no active joints"));
        }
        let lower = limits.iter().map(|limit| limit.lower).collect::<Vec<_>>();
        let upper = limits.iter().map(|limit| limit.upper).collect::<Vec<_>>();
        let velocity = limits
            .iter()
            .map(|limit| limit.velocity_upper.abs().max(limit.velocity_lower.abs()))
            .collect::<Vec<_>>();
        let acceleration = velocity
            .iter()
            .map(|value| value * 10.0)
            .collect::<Vec<_>>();
        let jerk = acceleration
            .iter()
            .map(|value| value * 10.0)
            .collect::<Vec<_>>();
        let effort = limits.iter().map(|limit| limit.effort).collect::<Vec<_>>();
        let joint_limits = JointLimits::new(
            Bounds::new("trajopt.position", lower.clone(), upper.clone())
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
            Bounds::symmetric("trajopt.velocity", &velocity)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
            Bounds::symmetric("trajopt.acceleration", &acceleration)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
            Bounds::symmetric("trajopt.jerk", &jerk)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
            Bounds::symmetric("trajopt.effort", &effort)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
        )
        .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        let cspace = PositionCSpaceCost::new(
            CSpaceCostCfg::new(
                CSpaceCostType::Position,
                &[cfg.cspace_weight, 0.0],
                &[0.02, 0.02],
                joint_limits,
            )
            .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?
            .with_compute_effort(false),
        )
        .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        let tool_frames = kinematics.tool_frames().to_vec();
        let pose_cost = ToolPoseCost::new(
            ToolPoseCostCfg::rigid(&[cfg.pose_weight, cfg.pose_weight], tool_frames)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
        )
        .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        let scene_collision = SceneCollisionCost::new(
            SceneCollisionCostCfg::new(&[cfg.collision_weight], cfg.collision_margin)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
        )
        .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        let ik = IkSolver::new(kinematics.clone(), IkSolverCfg::default())
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))?;
        let dof = lower.len();
        let controls = cfg.trajectory_steps + 1;
        let spans = controls.saturating_sub(3);
        let duration = cfg.knot_dt * spans as f32;
        let samples = (duration / cfg.max_dt).ceil() as usize + 1;
        let sphere_count = kinematics.num_spheres();
        let joint_names = kinematics.joint_names().to_vec();
        let spline = SplineTrajectory::new(
            Tensor::zeros(&[1, controls, dof])?,
            joint_names,
            TrajectoryTiming::Uniform(
                UniformTiming::new(Tensor::filled(&[1], cfg.knot_dt)?)
                    .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            ),
        )
        .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let workspace = TrajOptWorkspace {
            controls: Tensor::zeros(&[1, controls, dof])?,
            buffer: JointStateBuffer::zeros(&[1, samples], dof, true)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            dense_state: JointState::zeros(&[1, samples, dof], None)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            fk_state: kinematics
                .allocate_state(1, samples)
                .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?,
            fk_workspace: KinematicsWorkspace::new(&kinematics),
            spline,
            interpolation: InterpolationWorkspace::new(dof)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            cspace: CostOutput::zeros_position(&[1, samples, dof])
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
            scene: CostOutput::zeros(&[1, samples], &[1, samples, sphere_count, 4])
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
            cspace_defaults: PositionCSpaceWorkspace::new(1, samples, dof)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?,
        };
        Ok(Self {
            kinematics,
            cfg,
            cspace,
            pose_cost,
            scene_collision,
            scene: None,
            lower,
            upper,
            ik,
            last_problem_batch_size: 0,
            workspace,
        })
    }

    /// Configuration this solver was built with.
    pub const fn cfg(&self) -> &TrajOptConfig {
        &self.cfg
    }

    /// Active joint names in state order.
    pub fn joint_names(&self) -> &[String] {
        self.kinematics.joint_names()
    }

    /// Forward kinematics this solver evaluates.
    pub fn kinematics(&self) -> &Kinematics {
        &self.kinematics
    }

    /// The single IK solver owned by this trajectory optimizer.
    ///
    /// A motion planner must use this solver instead of constructing a second
    /// IK instance for the same model.
    pub fn ik(&self) -> &IkSolver {
        &self.ik
    }

    /// Mutable access to the single owned IK solver.
    pub fn ik_mut(&mut self) -> &mut IkSolver {
        &mut self.ik
    }

    /// The collision world currently shared with the motion planner.
    pub fn scene(&self) -> Option<&Scene> {
        self.scene.as_deref()
    }

    /// Replace the per-link tool-pose criteria without rebuilding the solver.
    ///
    /// The vector must follow the configured tool-frame order.
    pub fn update_tool_criteria(
        &mut self,
        criteria: Vec<ToolPoseCriteria>,
    ) -> Result<(), TrajOptError> {
        let current = self.pose_cost.cfg();
        let next = ToolPoseCostCfg {
            base: current.base.clone(),
            tool_frames: current.tool_frames.clone(),
            criteria,
        };
        self.pose_cost =
            ToolPoseCost::new(next).map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        Ok(())
    }

    /// Replace the tool-pose criteria of named frames in the pose cost and owned IK.
    ///
    /// Updates are applied atomically: every frame and criterion is validated
    /// before either cost is rebuilt.
    pub fn update_tool_pose_criteria(
        &mut self,
        updates: &[(String, ToolPoseCriteria)],
    ) -> Result<(), TrajOptError> {
        let mut criteria = self.pose_cost.cfg().criteria.clone();
        let tool_frames = self.pose_cost.cfg().tool_frames.clone();
        for (frame, update) in updates {
            let index = tool_frames
                .iter()
                .position(|candidate| candidate == frame)
                .ok_or(TrajOptError::InvalidInput(
                    "tool_pose_criteria contains an unknown tool frame",
                ))?;
            update
                .validate()
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
            criteria[index] = update.clone();
        }
        self.ik
            .update_tool_pose_criteria(updates)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))?;
        self.pose_cost = ToolPoseCost::new(ToolPoseCostCfg {
            base: self.pose_cost.cfg().base.clone(),
            tool_frames,
            criteria,
        })
        .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        Ok(())
    }

    /// Enable or disable tool-pose tracking on the named frames; `None` selects all.
    pub fn set_tool_pose_tracking(
        &mut self,
        frames: Option<&[String]>,
        enabled: bool,
    ) -> Result<(), TrajOptError> {
        let enabled_criteria = ToolPoseCriteria::default().with_tolerance([1.0e-8; 2], [1.0e-8; 2]);
        let disabled_criteria = ToolPoseCriteria::disabled();
        let mut criteria = self.pose_cost.cfg().criteria.clone();
        let tool_frames = self.pose_cost.cfg().tool_frames.clone();
        let indices: Vec<usize> = match frames {
            None => (0..criteria.len()).collect(),
            Some(names) => {
                let mut indices = Vec::with_capacity(names.len());
                for name in names {
                    let index = tool_frames
                        .iter()
                        .position(|candidate| candidate == name)
                        .ok_or(TrajOptError::InvalidInput(
                            "tool_pose_tracking contains an unknown tool frame",
                        ))?;
                    indices.push(index);
                }
                indices
            }
        };
        for index in indices {
            criteria[index] = if enabled {
                enabled_criteria.clone()
            } else {
                disabled_criteria.clone()
            };
        }
        self.ik
            .set_tool_pose_tracking(frames, enabled)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))?;
        self.pose_cost = ToolPoseCost::new(ToolPoseCostCfg {
            base: self.pose_cost.cfg().base.clone(),
            tool_frames,
            criteria,
        })
        .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        Ok(())
    }

    /// Replace relative-transform criteria for named tool frames.
    ///
    /// Criteria are validated and retained by the owned IK solver; the static
    /// trajectory-optimizer objective does not evaluate relative targets.
    pub fn update_tool_relative_transform_criteria(
        &mut self,
        updates: &[(String, ToolRelativeTransformCriteria)],
    ) -> Result<(), TrajOptError> {
        self.ik
            .update_tool_relative_transform_criteria(updates)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))
    }

    /// Stored relative-transform criteria of a tool frame, when set.
    pub fn relative_criteria(&self, frame: &str) -> Option<&ToolRelativeTransformCriteria> {
        self.ik.relative_criteria(frame)
    }

    /// Replace tool velocity-limit criteria for named tool frames.
    ///
    /// Criteria are validated and retained by the owned IK solver; the static
    /// trajectory-optimizer objective does not evaluate tool speed limits.
    pub fn update_tool_velocity_limit_criteria(
        &mut self,
        updates: &[(String, ToolVelocityLimitCriteria)],
    ) -> Result<(), TrajOptError> {
        self.ik
            .update_tool_velocity_limit_criteria(updates)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))
    }

    /// Stored tool velocity-limit criteria of a tool frame, when set.
    pub fn velocity_limit_criteria(&self, frame: &str) -> Option<&ToolVelocityLimitCriteria> {
        self.ik.velocity_limit_criteria(frame)
    }

    /// Whether joint-position tracking is active in the owned IK solver.
    pub fn joint_position_tracking(&self) -> bool {
        self.ik.joint_position_tracking()
    }

    /// Enable joint-position tracking in seeding and ranking.
    pub fn enable_joint_position_tracking(&mut self) {
        self.ik.enable_joint_position_tracking();
    }

    /// Disable joint-position tracking in seeding and ranking.
    pub fn disable_joint_position_tracking(&mut self) {
        self.ik.disable_joint_position_tracking();
    }

    /// Replace one link's mass, center of mass, and inertia selectively.
    pub fn update_link_inertial(
        &mut self,
        link: &str,
        mass: Option<f32>,
        com: Option<[f32; 3]>,
        inertia: Option<[f32; 6]>,
    ) -> Result<(), TrajOptError> {
        self.ik
            .update_link_inertial(link, mass, com, inertia)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))
    }

    /// Replace several link inertials atomically.
    pub fn update_links_inertial(
        &mut self,
        updates: &[LinkInertialUpdate],
    ) -> Result<(), TrajOptError> {
        self.ik
            .update_links_inertial(updates)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))
    }

    /// Sample feasible joint configurations `[n <= num_samples, dof]`.
    pub fn sample_configs(
        &mut self,
        num_samples: usize,
        rejection_ratio: usize,
    ) -> Result<Tensor, TrajOptError> {
        self.ik
            .sample_configs(num_samples, rejection_ratio)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))
    }

    /// Clear cached shape state; this CPU backend keeps no per-shape cache.
    pub fn reset_shape(&mut self) {
        self.ik.reset_shape();
        self.last_problem_batch_size = 0;
    }

    /// Reset graph replay state; the CPU reference path has no CUDA graph to reset.
    pub fn reset_cuda_graph(&mut self) {
        self.ik.reset_cuda_graph();
    }

    /// Release cached solve state held by the wrapper-backed solver.
    pub fn destroy(&mut self) {
        self.scene = None;
        self.last_problem_batch_size = 0;
        self.ik.destroy();
    }

    /// Number of optimization problems in the last solve.
    pub fn problem_batch_size(&self) -> usize {
        self.last_problem_batch_size
    }

    /// Replay the owned IK seed window from its first sample.
    pub fn reset_seed(&mut self) {
        self.ik.reset_seed();
    }

    /// Replace the world scene while keeping collision buffers and seeds.
    pub fn update_world(&mut self, scene: Scene) {
        self.scene = Some(Arc::new(scene));
    }

    /// Optimize a joint-space path between two measured configurations.
    ///
    /// An infeasible joint goal or collision margin produces a no-solution
    /// result; it is not an error.
    pub fn solve_cspace(
        &mut self,
        start: &JointState,
        goal: &JointState,
    ) -> Result<TrajOptResult, TrajOptError> {
        let start_values = self.joint_vector(start, "start")?;
        let goal_values = self.joint_vector(goal, "goal")?;
        self.last_problem_batch_size = 1;
        for (joint, value) in goal_values.iter().enumerate() {
            if *value < self.lower[joint] || *value > self.upper[joint] {
                return Ok(TrajOptResult::no_solution(format!(
                    "goal joint {joint} is outside the configured limits"
                )));
            }
        }
        let mut controls = self.linear_controls(&start_values, &goal_values);
        let mut cost = f32::INFINITY;
        let mut iterations = 0usize;
        let mut best = None;
        for _ in 0..self.cfg.outer_iterations {
            for budget in [self.cfg.initial_max_iters, self.cfg.finetune_max_iters] {
                for _ in 0..budget {
                    iterations += 1;
                    let positions = self.dense_positions(&controls)?;
                    let next = self.path_cost(&positions, None)?;
                    if (cost - next.total).abs() <= self.cfg.cost_tolerance || !next.feasible {
                        cost = next.total;
                        // Keep the controls that produced `positions`. The
                        // final `relax_towards_goal` mutation must not be used
                        // to rebuild a trajectory the cost never evaluated.
                        best = Some((positions, controls.clone(), next));
                        break;
                    }
                    cost = next.total;
                    best = Some((positions, controls.clone(), next));
                    controls = self.relax_towards_goal(&controls, &goal_values);
                }
            }
        }
        let (positions, best_controls, metrics) =
            best.ok_or(TrajOptError::InvalidInput("no descent stage ran"))?;
        if !metrics.feasible || metrics.collision_cost > 0.0 {
            return Ok(TrajOptResult::no_solution(
                "the path violates the configured collision margin",
            ));
        }
        let plan = self.plan_for(&best_controls, self.cfg.max_dt)?;
        let samples = plan.samples();
        let dt = plan.dt().ok_or(TrajOptError::Trajectory(
            "the dense plan has no uniform time step".to_owned(),
        ))?;
        Ok(TrajOptResult {
            success: true,
            cost: metrics.total,
            duration: (samples.saturating_sub(1)) as f32 * dt,
            valid_steps: samples,
            total_steps: samples,
            dt,
            iterations,
            knot_dt: self.cfg.knot_dt,
            joint_names: self.kinematics.joint_names().to_vec(),
            positions: Some(positions),
            control_points: Some(best_controls),
            reason: None,
        })
    }

    /// Optimize a joint-space path into caller-owned buffers.
    ///
    /// The solver reuses its spline, interpolation, and cost buffers. A warmed
    /// call performs no heap allocation as long as `positions` has enough
    /// capacity for the dense trajectory.
    pub fn solve_cspace_values(
        &mut self,
        start: &[f32],
        goal: &[f32],
        positions: &mut Vec<f32>,
        scratch: &mut TrajOptScratch<'_>,
    ) -> Result<bool, TrajOptError> {
        let TrajOptScratch {
            dt,
            cost,
            duration,
            iterations,
        } = &mut *scratch;
        let dof = self.kinematics.dof();
        if start.len() != dof || goal.len() != dof {
            return Err(TrajOptError::InvalidInput(
                "start and goal must be one state in joint order",
            ));
        }
        if !start.iter().chain(goal).all(|value| value.is_finite()) {
            return Err(TrajOptError::InvalidInput("joint states must be finite"));
        }
        for (joint, &value) in goal.iter().enumerate() {
            if value < self.lower[joint] || value > self.upper[joint] {
                return Ok(false);
            }
        }
        self.linear_controls_into(start, goal);
        let mut best_cost = f32::INFINITY;
        let mut steps_run = 0usize;
        'stages: for _ in 0..self.cfg.outer_iterations {
            for budget in [self.cfg.initial_max_iters, self.cfg.finetune_max_iters] {
                for _ in 0..budget {
                    steps_run += 1;
                    self.dense_scratch()?;
                    let (next, feasible, _collision) = self.path_cost_scratch()?;
                    if (best_cost - next).abs() <= self.cfg.cost_tolerance || !feasible {
                        best_cost = next;
                        break 'stages;
                    }
                    best_cost = next;
                    self.relax_controls_into(goal);
                }
            }
        }
        if !best_cost.is_finite() {
            return Ok(false);
        }
        let (_, feasible, collision) = self.path_cost_scratch()?;
        if !feasible || collision > 0.0 {
            return Ok(false);
        }
        let samples = self.dense_scratch()?;
        let actual_dt = self
            .workspace
            .buffer
            .dt()
            .and_then(|tensor| tensor.data().first().copied())
            .ok_or_else(|| {
                TrajOptError::Trajectory("the dense plan has no uniform time step".to_owned())
            })?;
        positions.resize(samples * dof, 0.0);
        positions.copy_from_slice(self.workspace.buffer.position().data());
        **dt = actual_dt;
        **cost = best_cost;
        **duration = (samples.saturating_sub(1)) as f32 * actual_dt;
        **iterations = steps_run;
        Ok(true)
    }

    fn linear_controls_into(&mut self, start: &[f32], goal: &[f32]) {
        let controls = self.workspace.controls.data_mut();
        let count = self.cfg.trajectory_steps + 1;
        let dof = goal.len();
        for step in 0..count {
            let alpha = step as f32 / (count - 1) as f32;
            for joint in 0..dof {
                let linear = start[joint] + alpha * (goal[joint] - start[joint]);
                controls[step * dof + joint] = if count >= 6 {
                    if step < 3 {
                        start[joint]
                    } else if step + 3 >= count {
                        goal[joint]
                    } else {
                        linear
                    }
                } else {
                    linear
                };
            }
        }
    }

    fn relax_controls_into(&mut self, goal: &[f32]) {
        let controls = self.workspace.controls.data_mut();
        let horizon = self.cfg.trajectory_steps + 1;
        let dof = goal.len();
        let (first, end) = if horizon >= 6 {
            (3, horizon - 3)
        } else {
            (1, horizon.saturating_sub(1))
        };
        for step in first..end {
            let alpha = 0.1 * (step as f32 / horizon as f32);
            for (joint, &target) in goal.iter().enumerate().take(dof) {
                let index = step * dof + joint;
                controls[index] += alpha * (target - controls[index]);
            }
        }
    }

    fn dense_scratch(&mut self) -> Result<usize, TrajOptError> {
        let TrajOptWorkspace {
            buffer,
            spline,
            interpolation,
            ..
        } = &mut self.workspace;
        let plan = InterpolationPlan::new(spline, InterpolationRequest::new(self.cfg.max_dt))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        buffer
            .resize(&[1, plan.samples()], plan.dof(), plan.dt().is_some())
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        interpolate_into(spline, plan, buffer, interpolation)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        Ok(plan.samples())
    }

    fn path_cost_scratch(&mut self) -> Result<(f32, bool, f32), TrajOptError> {
        let dof = self.kinematics.dof();
        let spheres = self.kinematics.num_spheres();
        let TrajOptWorkspace {
            buffer,
            dense_state,
            fk_state,
            fk_workspace,
            cspace,
            scene,
            cspace_defaults,
            ..
        } = &mut self.workspace;
        let samples = buffer.position().shape()[1];
        cspace.value.resize(&[1, samples], 0.0)?;
        cspace
            .gradient
            .position
            .as_mut()
            .expect("the c-space output owns a position gradient")
            .resize(&[1, samples, dof], 0.0)?;
        cspace
            .gradient
            .torque
            .as_mut()
            .expect("the c-space output owns a torque gradient")
            .resize(&[1, samples, dof], 0.0)?;
        cspace_defaults.resize(1, samples, dof)?;
        dense_state.position_mut().resize(&[1, samples, dof], 0.0)?;
        dense_state
            .position_mut()
            .data_mut()
            .copy_from_slice(buffer.position().data());
        fk_state.resize(1, samples)?;
        self.kinematics
            .forward_into(fk_state, fk_workspace, dense_state)
            .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
        let inputs = PositionCSpaceInputs::new(buffer.position());
        self.cspace.forward_into(cspace, &inputs, cspace_defaults)?;
        let mut total = cspace.value.data().iter().copied().sum::<f32>();
        let mut collision_cost = 0.0f32;
        if let Some(world) = self.scene.as_deref() {
            scene.value.resize(&[1, samples], 0.0)?;
            scene
                .gradient
                .spheres
                .as_mut()
                .expect("the scene output owns a sphere gradient")
                .resize(&[1, samples, spheres, 4], 0.0)?;
            self.scene_collision
                .forward_into(scene, world, fk_state.robot_spheres(), None)?;
            collision_cost = scene.value.data()[0];
            total += collision_cost;
        }
        Ok((
            total,
            collision_cost <= 0.0 && total.is_finite(),
            collision_cost,
        ))
    }

    /// Optimize a Cartesian path by seeding the endpoint with the owned IK solver.
    pub fn solve_pose(
        &mut self,
        start: &JointState,
        goal: &GoalToolPose,
    ) -> Result<TrajOptResult, TrajOptError> {
        let ik = self
            .ik
            .solve_pose(goal, Some(start), None, 1)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))?;
        if !ik.success().first().copied().unwrap_or(false) {
            return Ok(TrajOptResult::no_solution(
                "the IK endpoint seeder found no feasible configuration",
            ));
        }
        let solution = ik.solution();
        let dof = self.kinematics.dof();
        if solution.shape().len() != 3 || solution.shape()[2] != dof {
            return Err(TrajOptError::Ik(
                "the IK solution has the wrong joint dimension".to_owned(),
            ));
        }
        let values = solution.data()[..dof].to_vec();
        let goal_state = JointState::from_position(
            Tensor::new(&[1, dof], values)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            Some(self.kinematics.joint_names().to_vec()),
        )
        .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        self.solve_cspace(start, &goal_state)
    }

    /// Evaluate a candidate joint seed against a Cartesian goal pose.
    pub fn evaluate_pose_seed(
        &mut self,
        start: &JointState,
        goal_pose: &Pose,
        seed: &JointState,
    ) -> Result<SeedEvaluation, TrajOptError> {
        self.evaluate_seed(start, seed, goal_pose)
    }

    /// Evaluate a candidate joint seed against a joint-space goal configuration.
    ///
    /// The goal pose is the forward kinematics of `goal`, which makes this the
    /// dual of [`Self::evaluate_pose_seed`] when both describe the same target.
    pub fn evaluate_cspace_seed(
        &mut self,
        start: &JointState,
        goal: &JointState,
        seed: &JointState,
    ) -> Result<SeedEvaluation, TrajOptError> {
        let goal_pose = self.goal_pose_from_joints(goal)?;
        self.evaluate_seed(start, seed, &goal_pose)
    }

    /// Refine the dense time step of a successful result.
    ///
    /// A `max_dt` no larger than the stored knot step yields the stored step;
    /// a smaller request increases the sample count and is clamped by the
    /// finetune iteration budget.
    pub fn refine_timestep(
        &self,
        result: &TrajOptResult,
        max_dt: f32,
    ) -> Result<f32, TrajOptError> {
        result.require_consumable()?;
        let controls = result
            .control_points
            .as_ref()
            .ok_or(TrajOptError::InvalidInput("result has no spline controls"))?;
        self.refine_controls_timestep(controls, result.knot_dt, max_dt)
    }

    /// Refine the dense time step of a control polygon and knot step.
    ///
    /// A `max_dt` no larger than the stored knot step yields the stored step;
    /// a smaller request increases the sample count and is clamped by the
    /// finetune iteration budget.
    pub fn refine_controls_timestep(
        &self,
        controls: &Tensor,
        knot_dt: f32,
        max_dt: f32,
    ) -> Result<f32, TrajOptError> {
        if !knot_dt.is_finite() || knot_dt <= 0.0 || !max_dt.is_finite() || max_dt <= 0.0 {
            return Err(TrajOptError::InvalidInput(
                "times must be finite and positive",
            ));
        }
        let mut requested = max_dt.min(knot_dt);
        let mut dt = requested;
        for _ in 0..self.cfg.finetune_max_iters {
            let spline = self.spline(controls, knot_dt)?;
            let plan = InterpolationPlan::new(&spline, InterpolationRequest::new(requested))
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
            dt = plan.dt().ok_or(TrajOptError::Trajectory(
                "the refined plan has no time step".to_owned(),
            ))?;
            if dt >= requested - 1.0e-6 {
                break;
            }
            requested = dt;
        }
        Ok(dt)
    }

    /// Interpolate a control polygon into a dense joint state with derivatives.
    ///
    /// The returned state carries position, velocity, acceleration, jerk, and
    /// the actual uniform time step; `max_dt` is an upper bound on that step.
    pub fn interpolate_controls(
        &self,
        controls: &Tensor,
        knot_dt: f32,
        max_dt: f32,
    ) -> Result<JointState, TrajOptError> {
        if !knot_dt.is_finite() || knot_dt <= 0.0 {
            return Err(TrajOptError::InvalidInput(
                "knot_dt must be finite and positive",
            ));
        }
        let spline = self.spline(controls, knot_dt)?;
        let plan = InterpolationPlan::new(&spline, InterpolationRequest::new(max_dt))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let mut buffer = plan
            .allocate()
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let mut workspace = InterpolationWorkspace::new(plan.dof())
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        interpolate_into(&spline, plan, &mut buffer, &mut workspace)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        buffer
            .into_joint_state(Some(self.kinematics.joint_names().to_vec()))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))
    }

    /// Time step used by the dense interpolation of a successful result.
    pub fn compute_trajectory_dt(&self, result: &TrajOptResult) -> Result<f32, TrajOptError> {
        self.refine_timestep(result, self.cfg.max_dt)
    }

    /// Build the trimmed, interpolated trajectory of a successful result.
    ///
    /// # Errors
    ///
    /// Returns a typed error when the result is a failure or still has padding.
    pub fn get_interpolated_trajectory(
        &self,
        result: &TrajOptResult,
        max_dt: f32,
    ) -> Result<JointState, TrajOptError> {
        result.require_consumable()?;
        let controls = result
            .control_points
            .as_ref()
            .ok_or(TrajOptError::InvalidInput("result has no spline controls"))?;
        self.interpolate_controls(controls, result.knot_dt, max_dt)
    }

    fn joint_vector(
        &self,
        state: &JointState,
        what: &'static str,
    ) -> Result<Vec<f32>, TrajOptError> {
        let position = state.position();
        let shape = position.shape();
        let valid = match shape {
            [batch, dof] => *batch == 1 && *dof == self.kinematics.dof(),
            [batch, horizon, dof] => *batch == 1 && *horizon == 1 && *dof == self.kinematics.dof(),
            _ => false,
        };
        if !valid {
            return Err(TrajOptError::InvalidInput(match what {
                "start" => "start must be one state in joint order",
                _ => "goal must be one state in joint order",
            }));
        }
        let values = position.data().to_vec();
        if !values.iter().all(|value| value.is_finite()) {
            return Err(TrajOptError::InvalidInput("joint states must be finite"));
        }
        Ok(values)
    }

    fn linear_controls(&self, start: &[f32], goal: &[f32]) -> Tensor {
        let count = self.cfg.trajectory_steps + 1;
        let mut values = Vec::with_capacity(count * start.len());
        for step in 0..count {
            let alpha = step as f32 / (count - 1) as f32;
            for (index, from) in start.iter().enumerate() {
                let linear = from + alpha * (goal[index] - from);
                values.push(if count >= 6 {
                    if step < 3 {
                        *from
                    } else if step + 3 >= count {
                        goal[index]
                    } else {
                        linear
                    }
                } else {
                    linear
                });
            }
        }
        Tensor::new(&[1, count, start.len()], values)
            .expect("the linear control layout is validated at construction")
    }

    fn relax_towards_goal(&self, controls: &Tensor, goal: &[f32]) -> Tensor {
        let mut values = controls.data().to_vec();
        let horizon = controls.shape()[1];
        let dof = goal.len();
        let (first, end) = if horizon >= 6 {
            (3, horizon - 3)
        } else {
            (1, horizon.saturating_sub(1))
        };
        for step in first..end {
            let alpha = 0.1 * (step as f32 / horizon as f32);
            for (joint, &target) in goal.iter().enumerate() {
                let index = step * dof + joint;
                values[index] += alpha * (target - values[index]);
            }
        }
        Tensor::new(controls.shape(), values)
            .expect("the relaxed control layout matches the source")
    }

    fn spline(&self, controls: &Tensor, knot_dt: f32) -> Result<SplineTrajectory, TrajOptError> {
        SplineTrajectory::new(
            controls.clone(),
            self.kinematics.joint_names().to_vec(),
            TrajectoryTiming::Uniform(
                UniformTiming::new(
                    Tensor::filled(&[1], knot_dt)
                        .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
                )
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            ),
        )
        .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))
    }

    fn plan_for(&self, controls: &Tensor, max_dt: f32) -> Result<InterpolationPlan, TrajOptError> {
        let spline = self.spline(controls, self.cfg.knot_dt)?;
        InterpolationPlan::new(&spline, InterpolationRequest::new(max_dt))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))
    }

    fn dense_positions(&self, controls: &Tensor) -> Result<Tensor, TrajOptError> {
        let plan = self.plan_for(controls, self.cfg.max_dt)?;
        let mut buffer = plan
            .allocate()
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let mut workspace = InterpolationWorkspace::new(plan.dof())
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let spline = self.spline(controls, self.cfg.knot_dt)?;
        interpolate_into(&spline, plan, &mut buffer, &mut workspace)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        Ok(buffer
            .into_joint_state(None)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?
            .position()
            .clone())
    }

    fn path_cost(
        &mut self,
        positions: &Tensor,
        goal: Option<&GoalToolPose>,
    ) -> Result<PathMetrics, TrajOptError> {
        let cspace = self
            .cspace
            .forward(&PositionCSpaceInputs::new(positions))
            .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
        let mut total = cspace.value.data().iter().copied().sum::<f32>();
        let mut collision_cost = 0.0f32;
        let mut position_error = 0.0f32;
        let mut rotation_error = 0.0f32;
        if let Some(scene) = self.scene.as_ref() {
            let joint_state = JointState::from_position(positions.clone(), None)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
            let state = self
                .kinematics
                .forward(&joint_state)
                .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
            let collision = self
                .scene_collision
                .forward(scene, state.robot_spheres(), None)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
            collision_cost = collision.value.data().iter().copied().sum::<f32>();
            total += collision_cost;
        }
        if let Some(goal) = goal {
            let joint_state = JointState::from_position(positions.clone(), None)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
            let state = self
                .kinematics
                .forward(&joint_state)
                .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
            let output = self
                .pose_cost
                .forward(state.tool_poses(), goal, &[0], None)
                .map_err(|error| TrajOptError::Cost(format!("{error:?}")))?;
            total += output.output.value.data().iter().copied().sum::<f32>();
            position_error = output
                .position_distance
                .data()
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
            rotation_error = output
                .rotation_distance
                .data()
                .iter()
                .copied()
                .fold(0.0f32, f32::max);
        }
        Ok(PathMetrics {
            total,
            cspace_cost: cspace.value.data().iter().copied().sum::<f32>(),
            collision_cost,
            position_error,
            rotation_error,
            feasible: collision_cost <= 0.0 && total.is_finite(),
        })
    }

    fn evaluate_seed(
        &mut self,
        start: &JointState,
        seed: &JointState,
        goal_pose: &Pose,
    ) -> Result<SeedEvaluation, TrajOptError> {
        let start_values = self.joint_vector(start, "start")?;
        let seed_values = self.joint_vector(seed, "goal")?;
        let controls = self.linear_controls(&start_values, &seed_values);
        let positions = self.dense_positions(&controls)?;
        let frames = self.kinematics.tool_frames().to_vec();
        let goal_entries = frames
            .into_iter()
            .map(|frame| (frame, goal_pose.clone()))
            .collect::<Vec<_>>();
        let goal = GoalToolPose::from_poses(&goal_entries, 1)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let metrics = self.path_cost(&positions, Some(&goal))?;
        let plan = self.plan_for(&controls, self.cfg.max_dt)?;
        let duration =
            (plan.samples().saturating_sub(1)) as f32 * plan.dt().unwrap_or(self.cfg.knot_dt);
        Ok(SeedEvaluation {
            cost: metrics.total,
            pose_cost: metrics.total - metrics.cspace_cost - metrics.collision_cost,
            cspace_cost: metrics.cspace_cost,
            collision_cost: metrics.collision_cost,
            position_error: metrics.position_error,
            rotation_error: metrics.rotation_error,
            duration,
        })
    }

    fn goal_pose_from_joints(&self, goal: &JointState) -> Result<Pose, TrajOptError> {
        let state = self
            .kinematics
            .forward(goal)
            .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
        let tool = state.tool_poses();
        let position = tool.position();
        let quaternion = tool.quaternion();
        if position.shape().len() != 4 || quaternion.shape().len() != 4 {
            return Err(TrajOptError::Kinematics(
                "tool poses have the wrong rank".to_owned(),
            ));
        }
        Pose::new(
            Tensor::new(&[1, 3], position.data()[..3].to_vec())
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
            Tensor::new(&[1, 4], quaternion.data()[..4].to_vec())
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?,
        )
        .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))
    }
}

struct PathMetrics {
    total: f32,
    cspace_cost: f32,
    collision_cost: f32,
    position_error: f32,
    rotation_error: f32,
    feasible: bool,
}
