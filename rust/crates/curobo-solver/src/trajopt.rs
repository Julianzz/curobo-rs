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

use curobo_collision::{Scene, SceneCapacity};
use curobo_core::{Mat3, Vec3};
use curobo_cost::{
    Bounds, CSpaceCostCfg, CSpaceCostType, CostError, CostGradient, CostOutput, JointLimits,
    RobotCostManagerCfg, SceneCollisionCost, SceneCollisionCostCfg, SelfCollisionCost,
    SelfCollisionCostCfg, StateCSpaceCost, StateCSpaceInputs, StateCSpaceWorkspace, ToolPoseCost,
    ToolPoseCostCfg, ToolPoseCriteria, ToolPoseOutput, ToolRelativeTransformCriteria,
    ToolVelocityLimitCriteria,
};
use curobo_kinematics::{Dynamics, Kinematics, KinematicsState, KinematicsWorkspace};
use curobo_optim::{LbfgsB, LbfgsBWorkspace, LbfgsConfig};
use curobo_trajectory::{
    BoundaryState, InterpolationPlan, InterpolationRequest, InterpolationWorkspace,
    JointStateBuffer, TimeOptConfig, TimeOptLimits, TimeOptRequest, TimeOptSolver,
    interpolate_into,
};
use curobo_types::{
    GoalToolPose, JointState, Pose, ShapeError, SplineTrajectory, Tensor, TimeOptTiming,
    TrajectoryTiming, TypeError, UniformTiming,
};
use std::fmt;
use std::sync::Arc;
use thiserror::Error;

use crate::geometry::angular_gradient;
use crate::objective::{Frame, chain_spheres, link_frames_into};
use crate::solver::LinkInertialUpdate;
use crate::solver::sphere_joint_columns;
use crate::trajectory_objective::{
    SolverObjective, TrajectoryObjectiveValue, accumulate_control_gradient,
};
use crate::{IkError, IkSolver, IkSolverCfg};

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

impl From<IkError> for TrajOptError {
    fn from(error: IkError) -> Self {
        Self::Ik(error.to_string())
    }
}

/// Structured classification of a trajectory result that carries no solution.
///
/// A no-solution result is not an error: optimizer exhaustion and an
/// unreachable goal are outcomes. [`TrajOptResult::failure`] reports which
/// outcome it is, so a caller no longer has to match on a reason string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoSolutionFailure {
    /// A goal joint value lies outside the configured joint limits.
    GoalOutsideLimits {
        /// Joint index that was out of range.
        joint: usize,
    },
    /// The dense path violates the configured collision margin.
    CollisionMargin,
    /// The owned IK endpoint seeder found no feasible configuration.
    UnreachableGoal,
    /// The bounded optimizer could not produce a usable iterate.
    OptimizerExhausted {
        /// Accepted iterations the optimizer completed.
        iterations: usize,
        /// Why the optimizer stopped, as its own error text.
        detail: String,
    },
    /// A caller-supplied description with no dedicated variant.
    Described(String),
}

impl fmt::Display for NoSolutionFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GoalOutsideLimits { joint } => {
                write!(
                    formatter,
                    "goal joint {joint} is outside the configured limits"
                )
            }
            Self::CollisionMargin => {
                formatter.write_str("the path violates the configured collision margin")
            }
            Self::UnreachableGoal => {
                formatter.write_str("the IK endpoint seeder found no feasible configuration")
            }
            Self::OptimizerExhausted { iterations, detail } => {
                write!(
                    formatter,
                    "the bounded optimizer produced no usable iterate after {iterations} iterations: {detail}"
                )
            }
            Self::Described(text) => formatter.write_str(text),
        }
    }
}

/// Typed failures of trajectory optimization and result consumption.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum TrajOptError {
    /// A configuration value is outside its supported range.
    #[error("invalid trajectory-optimizer config: {0}")]
    InvalidConfig(&'static str),
    /// A caller-supplied state or goal is malformed.
    #[error("invalid trajectory-optimizer input: {0}")]
    InvalidInput(&'static str),
    /// An internal invariant failed; the caller cannot fix this.
    #[error("internal trajectory-optimizer failure: {0}")]
    Internal(&'static str),
    /// A shared cost term rejected its input.
    #[error("cost failure: {0}")]
    Cost(#[from] CostError),
    /// The owned IK endpoint seeder failed.
    #[error("inverse-kinematics failure: {0}")]
    Ik(String),
    /// Forward kinematics rejected a seed.
    #[error("kinematics failure: {0}")]
    Kinematics(String),
    /// Spline construction or dense interpolation failed.
    #[error("trajectory failure: {0}")]
    Trajectory(String),
    /// TimeOpt rejected the fixed path during retiming.
    #[error("retiming failure: {0}")]
    TimeOpt(#[from] curobo_trajectory::TrajectoryError),
    /// A failed or no-solution result was consumed as a trajectory.
    #[error("the result has no usable trajectory (cost {cost}, reason: {reason})")]
    UnsuccessfulResult {
        /// Cost reported by the failed result.
        cost: f32,
        /// Why the result failed.
        reason: String,
    },
    /// A result with trailing padding was consumed without trimming.
    #[error("the result is padded: {valid_steps} of {total_steps} states are meaningful")]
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
    /// Robot self-collision term of the seed.
    pub self_collision_cost: f32,
    /// Maximum terminal tool position residual over links.
    pub position_error: f32,
    /// Maximum terminal tool rotation residual over links.
    pub rotation_error: f32,
    /// Physical duration of the seed path.
    pub duration: f32,
}

/// Budgets and weights of a reusable trajectory optimizer.
#[derive(Clone, Debug, PartialEq)]
pub struct TrajOptConfig {
    /// Iteration budget of the first bounded-solve restart; Python
    /// `initial_max_iters` default.
    ///
    /// The bounded optimizer runs one L-BFGS-B solve per restart with
    /// `initial_max_iters + finetune_max_iters` iterations. The two Python
    /// stages are not reproduced as separate stages: they only size that single
    /// budget.
    pub initial_max_iters: usize,
    /// Iteration budget of the second restart, summed into the single bounded
    /// solve with [`Self::initial_max_iters`]; Python `finetune_max_iters`
    /// default.
    pub finetune_max_iters: usize,
    /// Bounded-solve restarts; Python `outer_iterations` default for pose and
    /// joint-space plans.
    ///
    /// Each restart clears the L-BFGS curvature history and continues from the
    /// previous iterate, so a restart is a fresh quasi-Newton direction, not a
    /// new stage or a new seed.
    pub outer_iterations: usize,
    /// Number of dense samples in a control path, including both endpoints.
    pub trajectory_steps: usize,
    /// Nominal seconds between spline knots.
    pub knot_dt: f32,
    /// Largest time step allowed when interpolating the result.
    pub max_dt: f32,
    /// Weight of the joint-limit bound term of the c-space cost.
    pub cspace_weight: f32,
    /// Weight of the terminal joint-target attraction of the c-space cost.
    ///
    /// The target row is the goal configuration, evaluated on the terminal
    /// dense sample only. Without it a redundant arm has no reason to end at
    /// the goal configuration, because the only remaining terminal term is the
    /// tool pose. Zero disables the attraction. In STATE mode the weight
    /// multiplies the upstream position-bound scale (`1e4`).
    pub cspace_target_weight: f32,
    /// Whether the c-space term uses the five-component STATE cost.
    ///
    /// `true` selects the upstream STATE weights/activation/l2 block
    /// (`STATE_CSPACE_WEIGHTS`, `STATE_CSPACE_ACTIVATION`,
    /// `STATE_CSPACE_L2_WEIGHTS`). The default is `false` because the raw
    /// upstream l2 magnitudes are tuned against action-space derivatives: at a
    /// 0.1 s knot the physical second difference is `1/knot_dt^2` larger, so the
    /// acceleration regularizer outweighs the port's tool-pose and terminal
    /// target by orders of magnitude and moves the optimum off the goal
    /// (measured: Franka terminal joint error 0.125 rad with STATE on versus
    /// 5.9e-5 rad position-only). State mode is therefore opt-in until the
    /// derivative scale question is resolved; the position-only mode is
    /// mathematically unchanged from the previous release.
    pub cspace_state: bool,
    /// Weight of position and rotation pose residuals.
    pub pose_weight: f32,
    /// Weight of the scene-collision activation penalty.
    pub collision_weight: f32,
    /// Weight of the robot self-collision penalty.
    ///
    /// This is the trajectory optimizer's own weight (upstream
    /// `lbfgs_bspline_trajopt.yml` uses `1e4`) and is deliberately distinct
    /// from the IK solver's `self_collision_weight` in
    /// [`crate::IkSolverCfg`], which is `5000`. Self-collision is registered
    /// through [`curobo_cost::RobotCostManagerCfg`], so a model without
    /// collision spheres simply has no self-collision term.
    pub self_collision_weight: f32,
    /// Activation distance used to decide that a margin is infeasible.
    pub collision_margin: f32,
    /// Terminal position tolerance of a tool-pose goal, in meters.
    ///
    /// The default is upstream `solver_trajopt_cfg.py`'s `position_tolerance`;
    /// [`TrajOptResult::goal_reached`] applies it to the terminal dense sample.
    pub position_tolerance: f32,
    /// Terminal rotation tolerance of a tool-pose goal, in radians.
    ///
    /// The default is upstream `solver_trajopt_cfg.py`'s
    /// `rotation_tolerance`; [`TrajOptResult::goal_reached`] applies it to the
    /// terminal dense sample.
    pub rotation_tolerance: f32,
    /// Collision-world capacity the solver accepts.
    ///
    /// [`TrajOptSolver::update_world`] rejects a replacement scene whose
    /// capacity exceeds this budget. Storage lives in the `Scene`, so this is a
    /// declarative work bound, not a cached allocation. The default is
    /// [`DEFAULT_SCENE_CAPACITY`] (64 cuboids / 16 meshes / 64 spheres, …),
    /// which keeps previously working worlds such as 9 cuboids valid; raise it
    /// here (or through `MotionPlannerConfig`) for bigger worlds.
    pub scene_capacity: SceneCapacity,
    /// Number of trajectory seeds optimized per request.
    ///
    /// The first seed is the linear start-to-goal polygon the port has always
    /// used; further seeds are deterministic closed-form bulges of that path
    /// (alternating sign, no RNG). Each seed is optimized with the same bounded
    /// optimizer and workspace, and the cheapest feasible one is returned.
    /// `1` keeps the single-seed behaviour exactly and is the only value under
    /// which the warmed `curobo-motion` `plan_pose` path is allocation-free: a
    /// multi-seed solve allocates its per-seed summary vector.
    ///
    /// The owned IK endpoint seeder is not affected: its `solve_pose` argument
    /// is `return_seeds`, the number of ranked solutions returned per problem,
    /// not the number of seeds evaluated.
    pub num_seeds: usize,
    /// Whether to retime the optimized path with `TimeOptSolver`.
    ///
    /// When true (the upstream default) `solve_cspace`/`solve_pose` replace the
    /// uniform knot schedule with the optimized time table: the result carries
    /// its `TimeOptTiming` and `duration` equals that table's last node while
    /// dense sampling still honors `max_dt`. When false the result keeps the
    /// previous `UniformTiming` exactly. A path TimeOpt rejects is a typed
    /// [`TrajOptError::TimeOpt`], never a silent uniform fallback.
    ///
    /// The warmed, allocation-free `solve_cspace_values` path stays uniform:
    /// `TimeOptSolver::retime` allocates per request, and the planner's
    /// zero-allocation gate forbids that. Retiming therefore applies to the
    /// allocating solve path only.
    pub retime: bool,
    /// Relative improvement below which the bounded solve is considered
    /// converged.
    ///
    /// This is the optimizer's relative `ftol`: a restart stops when an accepted
    /// step reduces the cost by at most this fraction of
    /// `max(|previous cost|, 1)`. It is not an absolute cost tolerance.
    pub cost_tolerance: f32,
}

/// Smallest supported dense sample interval in seconds.
///
/// A smaller `max_dt` would ask the interpolator for an unbounded number of
/// samples per knot without improving accuracy: the spline itself is fixed by
/// `knot_dt` and `trajectory_steps`.
pub const MIN_MAX_DT: f32 = 1.0e-4;

/// Largest dense sample count one trajectory may produce.
///
/// The motion planner allocates its reusable result slots eagerly, each holding
/// `max_steps * dof` floats, so an unbounded horizon would turn one
/// configuration value into a multi-gigabyte allocation. 4096 samples is far
/// above any supported `knot_dt`/`max_dt` ratio (the default yields 29) while
/// keeping a seven-joint robot under 128 KiB per slot.
pub const MAX_TRAJECTORY_STEPS: usize = 4096;

/// Default collision-world capacity a solver accepts.
///
/// This is a declarative budget, not a cached allocation: scene storage lives
/// in the [`Scene`] itself, so the cap buys no allocation safety and only stops
/// a caller from swapping in a world larger than the one they constructed the
/// solver for. It is deliberately well above [`SceneCapacity::default`] (8
/// cuboids / 2 meshes) so worlds that worked before an update contract existed
/// keep working; a 9-cuboid scene fits. Callers with larger worlds raise
/// `TrajOptConfig::scene_capacity` (or `MotionPlannerConfig`'s copy).
pub const DEFAULT_SCENE_CAPACITY: SceneCapacity = SceneCapacity {
    cuboid: 64,
    mesh: 16,
    capsule: 16,
    cylinder: 16,
    sphere: 64,
    voxel_grid: 4,
    voxels_per_grid: 1 << 20,
};

/// Upstream STATE c-space bound weights:
/// position, velocity, acceleration, jerk, effort.
pub const STATE_CSPACE_WEIGHTS: [f32; 5] = [1.0e4, 1.0e4, 1.0e2, 50.0, 1.0e2];

/// Upstream STATE squared-l2 regularization weights:
/// velocity, acceleration, jerk, torque, energy.
pub const STATE_CSPACE_L2_WEIGHTS: [f32; 5] = [1.0e3, 1.0e4, 5.0, 0.0, 1.0e4];

/// Derivative order of each upstream l2 entry.
///
/// Velocity is order 1, acceleration order 2, jerk order 3; the torque and
/// energy entries are inert because `compute_effort` is `false`.
const STATE_CSPACE_L2_ORDERS: [u32; 5] = [1, 2, 3, 0, 0];

/// Effective STATE squared-l2 weights for one knot interval.
///
/// The upstream weights `[1e3, 1e4, 5, 0, 1e4]` are tuned against action-space
/// differences `Δq`. This port evaluates physical spline derivatives
/// `d^n q / dt^n = Δq / knot_dt^n`, and a squared penalty on that derivative
/// carries `knot_dt^(2n)`: `w_eff[n] = w_upstream[n] * knot_dt^(2n)`. At the
/// default 0.1 s knot that is velocity `1e3 * 1e-2 = 10`, acceleration
/// `1e4 * 1e-4 = 1`, jerk `5 * 1e-6 = 5e-6`, which is the principled form of
/// the previously hand-tuned uniform `1e-2`.
#[must_use]
pub fn state_l2_weights(knot_dt: f32) -> [f32; 5] {
    let mut weights = STATE_CSPACE_L2_WEIGHTS;
    for (weight, order) in weights.iter_mut().zip(STATE_CSPACE_L2_ORDERS) {
        *weight *= knot_dt.powi(2 * order as i32);
    }
    weights
}

/// Upstream STATE activation distances, as a fraction of each bound range.
pub const STATE_CSPACE_ACTIVATION: [f32; 5] = [0.01; 5];

impl TrajOptConfig {
    /// Validate budgets, times, and the derived dense sample horizon.
    ///
    /// `max_dt` must be at least [`MIN_MAX_DT`], and the number of dense
    /// samples implied by `knot_dt * (trajectory_steps - 2)` at that `max_dt`
    /// must not exceed [`MAX_TRAJECTORY_STEPS`].
    ///
    /// # Errors
    ///
    /// Returns the name of the first rejected field.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.initial_max_iters == 0 || self.finetune_max_iters == 0 || self.outer_iterations == 0
        {
            return Err("iteration budgets must be positive");
        }
        if self.trajectory_steps < 4 {
            return Err("trajectory_steps must be at least 4 for a cubic spline");
        }
        if !self.knot_dt.is_finite() || self.knot_dt <= 0.0 {
            return Err("knot_dt must be finite and positive");
        }
        if !self.max_dt.is_finite() || self.max_dt <= 0.0 {
            return Err("max_dt must be finite and positive");
        }
        if self.max_dt < MIN_MAX_DT {
            return Err("max_dt must be at least 1e-4 seconds");
        }
        if !self.cost_tolerance.is_finite() || self.cost_tolerance < 0.0 {
            return Err("cost_tolerance must be finite and nonnegative");
        }
        if !self.self_collision_weight.is_finite() || self.self_collision_weight < 0.0 {
            return Err("self_collision_weight must be finite and nonnegative");
        }
        if !self.position_tolerance.is_finite() || self.position_tolerance <= 0.0 {
            return Err("position_tolerance must be finite and positive");
        }
        if !self.rotation_tolerance.is_finite() || self.rotation_tolerance <= 0.0 {
            return Err("rotation_tolerance must be finite and positive");
        }
        if self.num_seeds == 0 {
            return Err("num_seeds must be positive");
        }
        if self.max_samples()? > MAX_TRAJECTORY_STEPS {
            return Err("the configured horizon exceeds MAX_TRAJECTORY_STEPS");
        }
        Ok(())
    }

    /// Dense sample count of one control path at `knot_dt`/`max_dt`.
    ///
    /// The result is `ceil(duration / max_dt) + 1`, where `duration` is
    /// `knot_dt * (trajectory_steps - 2)`: the spline spans the interior
    /// knots the control path produces.
    ///
    /// # Errors
    ///
    /// Returns an error when the horizon is non-finite or exceeds
    /// [`MAX_TRAJECTORY_STEPS`] samples, so a float-to-integer conversion can
    /// never saturate silently.
    pub fn max_samples(&self) -> Result<usize, &'static str> {
        let controls = self.trajectory_steps.saturating_add(1);
        let spans = controls.saturating_sub(3);
        let duration = self.knot_dt * spans as f32;
        let samples = (duration / self.max_dt).ceil() + 1.0;
        if !samples.is_finite() || samples > MAX_TRAJECTORY_STEPS as f32 {
            return Err("the configured horizon exceeds MAX_TRAJECTORY_STEPS");
        }
        if samples < 2.0 {
            return Err("the configured horizon produces no dense samples");
        }
        Ok(samples as usize)
    }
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
            cspace_target_weight: 1.0,
            cspace_state: false,
            pose_weight: 10.0,
            collision_weight: 5.0,
            self_collision_weight: 1.0e4,
            collision_margin: 0.01,
            position_tolerance: 0.005,
            rotation_tolerance: 0.05,
            num_seeds: 1,
            scene_capacity: DEFAULT_SCENE_CAPACITY,
            retime: true,
            cost_tolerance: 1.0e-6,
        }
    }
}

/// One trajectory seed optimized by a multi-seed solve.
///
/// Reported in generation order: index `0` is the linear start-to-goal polygon,
/// higher indices are the deterministic bulged variants. Only multi-seed solves
/// expose these; a single-seed result keeps [`TrajOptResult::seeds`] `None` so
/// its contract is unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajOptSeed {
    /// Generation order of the seed.
    pub index: usize,
    /// Final weighted cost of the seed.
    pub cost: f32,
    /// Whether the seed ended outside both collision margins.
    pub feasible: bool,
    /// Accepted iterations of the seed.
    pub iterations: usize,
}

/// Goal a result is judged against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrajectoryGoal {
    /// Tool-pose goal: the terminal dense tool pose is compared with the
    /// configured tolerances.
    Pose,
    /// Joint goal: the terminal dense configuration is compared with the goal
    /// joints, and [`TrajOptResult::joint_goal_error`] reports the distance.
    Joint,
}

/// Default terminal position tolerance, upstream `position_tolerance`.
const DEFAULT_POSITION_TOLERANCE: f32 = 0.005;
/// Default terminal rotation tolerance, upstream `rotation_tolerance`.
const DEFAULT_ROTATION_TOLERANCE: f32 = 0.05;

/// One completed trajectory-optimization result.
///
/// A successful result owns its dense states, spline controls, and physical
/// timing. Failed and padded results deliberately carry no positions so that
/// consumption is a typed error instead of an empty trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct TrajOptResult {
    success: bool,
    cost: f32,
    cspace_cost: f32,
    collision_cost: f32,
    self_collision_cost: f32,
    pose_cost: f32,
    position_error: f32,
    rotation_error: f32,
    joint_goal_error: f32,
    goal: TrajectoryGoal,
    position_tolerance: f32,
    rotation_tolerance: f32,
    duration: f32,
    valid_steps: usize,
    total_steps: usize,
    dt: f32,
    iterations: usize,
    knot_dt: f32,
    joint_names: Vec<String>,
    positions: Option<Tensor>,
    control_points: Option<Tensor>,
    time_opt_timing: Option<TimeOptTiming>,
    seeds: Option<Vec<TrajOptSeed>>,
    failure: Option<NoSolutionFailure>,
    reason: Option<String>,
}

impl TrajOptResult {
    /// Build a no-solution result from a free-form description.
    ///
    /// Prefer [`TrajOptResult::no_solution_for`] when the outcome matches one
    /// of the structured [`NoSolutionFailure`] variants.
    pub fn no_solution(reason: impl Into<String>) -> Self {
        Self::no_solution_for(NoSolutionFailure::Described(reason.into()))
    }

    /// Build a no-solution result with a structured failure classification.
    ///
    /// The stored reason string is this classification's `Display` text.
    pub fn no_solution_for(failure: NoSolutionFailure) -> Self {
        Self {
            success: false,
            cost: f32::INFINITY,
            cspace_cost: f32::INFINITY,
            collision_cost: f32::INFINITY,
            self_collision_cost: f32::INFINITY,
            pose_cost: f32::INFINITY,
            position_error: f32::INFINITY,
            rotation_error: f32::INFINITY,
            joint_goal_error: f32::INFINITY,
            goal: TrajectoryGoal::Joint,
            position_tolerance: DEFAULT_POSITION_TOLERANCE,
            rotation_tolerance: DEFAULT_ROTATION_TOLERANCE,
            duration: 0.0,
            valid_steps: 0,
            total_steps: 0,
            dt: 0.0,
            iterations: 0,
            knot_dt: 0.0,
            joint_names: Vec::new(),
            positions: None,
            control_points: None,
            time_opt_timing: None,
            seeds: None,
            reason: Some(failure.to_string()),
            failure: Some(failure),
        }
    }

    /// Build a padded result for testing guarded consumption.
    pub fn padded(valid_steps: usize, total_steps: usize) -> Self {
        Self {
            success: true,
            cost: 0.0,
            cspace_cost: 0.0,
            collision_cost: 0.0,
            self_collision_cost: 0.0,
            pose_cost: 0.0,
            position_error: 0.0,
            rotation_error: 0.0,
            joint_goal_error: 0.0,
            goal: TrajectoryGoal::Joint,
            position_tolerance: DEFAULT_POSITION_TOLERANCE,
            rotation_tolerance: DEFAULT_ROTATION_TOLERANCE,
            duration: 0.0,
            valid_steps,
            total_steps,
            dt: 0.0,
            iterations: 0,
            knot_dt: 0.0,
            joint_names: Vec::new(),
            positions: None,
            control_points: None,
            time_opt_timing: None,
            seeds: None,
            failure: None,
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

    /// Joint-bound and terminal joint-target terms of the final cost.
    pub const fn cspace_cost(&self) -> f32 {
        self.cspace_cost
    }

    /// Scene-collision term of the final cost.
    pub const fn collision_cost(&self) -> f32 {
        self.collision_cost
    }

    /// Robot self-collision term of the final cost.
    pub const fn self_collision_cost(&self) -> f32 {
        self.self_collision_cost
    }

    /// Terminal tool-pose term of the final cost.
    pub const fn pose_cost(&self) -> f32 {
        self.pose_cost
    }

    /// Terminal tool position residual on the dense sample, in meters.
    pub const fn position_error(&self) -> f32 {
        self.position_error
    }

    /// Terminal tool rotation residual on the dense sample, in radians.
    pub const fn rotation_error(&self) -> f32 {
        self.rotation_error
    }

    /// Worst joint distance between the terminal dense configuration and the
    /// joint goal, in radians.
    ///
    /// Exposed for joint goals, where [`TrajectoryGoal::Pose`] tolerances do not
    /// apply. Safe to read for pose goals too: it is measured against the
    /// endpoint configuration the IK seeder produced.
    pub const fn joint_goal_error(&self) -> f32 {
        self.joint_goal_error
    }

    /// Goal this result was judged against.
    pub const fn goal(&self) -> TrajectoryGoal {
        self.goal
    }

    /// Terminal position tolerance this result carries, in meters.
    pub const fn position_tolerance(&self) -> f32 {
        self.position_tolerance
    }

    /// Terminal rotation tolerance this result carries, in radians.
    pub const fn rotation_tolerance(&self) -> f32 {
        self.rotation_tolerance
    }

    /// Whether the solved trajectory reached the goal within its tolerances.
    ///
    /// This is deliberately separate from [`TrajOptResult::is_success`].
    /// `is_success` is the optimizer/constraint outcome: a feasible path exists
    /// and the bounded solve produced one. `goal_reached` adds the goal
    /// criterion, which only a tool-pose goal has: the terminal dense position
    /// and rotation residuals must be inside the configured tolerances. A joint
    /// goal has no pose tolerance to meet, so it reports the solver outcome and
    /// exposes [`TrajOptResult::joint_goal_error`] instead of judging a joint
    /// distance in meters.
    pub fn goal_reached(&self) -> bool {
        if !self.success {
            return false;
        }
        match self.goal {
            TrajectoryGoal::Pose => {
                self.position_error <= self.position_tolerance
                    && self.rotation_error <= self.rotation_tolerance
            }
            TrajectoryGoal::Joint => true,
        }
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
    ///
    /// Mirrors the `Display` text of [`TrajOptResult::failure`].
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Structured classification of a no-solution result.
    ///
    /// `None` for successful results. This is `Some` for exactly the results
    /// where [`TrajOptResult::reason`] is `Some`.
    pub fn failure(&self) -> Option<&NoSolutionFailure> {
        self.failure.as_ref()
    }

    /// Dense positions `[1, N, D]` of a successful, unpadded result.
    pub fn positions(&self) -> Option<&Tensor> {
        self.positions.as_ref()
    }

    /// Spline controls `[1, C, D]` used to rebuild the interpolated path.
    pub fn control_points(&self) -> Option<&Tensor> {
        self.control_points.as_ref()
    }

    /// Retimed schedule of the result, when `retime` was active.
    ///
    /// The schedule is the `[1, 32]` squared-speed law plus its integrated
    /// `[1, G]` time table at uniform progress nodes; `None` means the result
    /// was sampled with `UniformTiming` from [`TrajOptResult::knot_dt`]. The
    /// dense samples always respect `max_dt` regardless of which timing was
    /// used, and [`TrajOptResult::duration`] equals the time table's last node
    /// for a retimed result.
    pub fn time_opt_timing(&self) -> Option<&TimeOptTiming> {
        self.time_opt_timing.as_ref()
    }

    /// Per-seed outcomes of a multi-seed solve, in generation order.
    ///
    /// `None` when [`TrajOptConfig::num_seeds`] is `1` (the single-seed
    /// contract is unchanged) or when the result is a no-solution repair.
    pub fn seeds(&self) -> Option<&[TrajOptSeed]> {
        self.seeds.as_deref()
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

/// Scratch shared by one bounded trajectory solve.
///
/// Everything is allocated when the solver is built, so a warmed
/// [`TrajOptSolver::solve_cspace_values`] call allocates nothing.
struct OptimizerScratch {
    /// `[knot_count, dof]` control polygon.
    controls: Vec<f32>,
    /// `[samples, dof]` dense position cotangent.
    position_gradient: Vec<f32>,
    /// `[samples, dof]` dense velocity cotangent.
    velocity_gradient: Vec<f32>,
    /// `[samples, dof]` dense acceleration cotangent.
    acceleration_gradient: Vec<f32>,
    /// `[samples, dof]` dense jerk cotangent.
    jerk_gradient: Vec<f32>,
    /// `[knot_count, dof]` control cotangent.
    control_gradient: Vec<f32>,
    /// `(knot_count - 2) * dof` interior iterate.
    parameters: Vec<f32>,
    /// `(knot_count - 2) * dof` interior cotangent output.
    parameter_gradient: Vec<f32>,
    /// `(knot_count - 2) * dof` tiled lower joint limits.
    lower: Vec<f32>,
    /// `(knot_count - 2) * dof` tiled upper joint limits.
    upper: Vec<f32>,
    /// `[knot_count, dof]` polygon of the best seed so far.
    best_controls: Vec<f32>,
}

struct TrajOptWorkspace {
    buffer: JointStateBuffer,
    dense_state: JointState,
    fk_state: KinematicsState,
    fk_workspace: KinematicsWorkspace,
    spline: SplineTrajectory,
    interpolation: InterpolationWorkspace,
    cspace: CostOutput,
    scene: CostOutput,
    pose: ToolPoseOutput,
    cspace_defaults: StateCSpaceWorkspace,
    target_position: Tensor,
    state_dt: Vec<f32>,
    self_collision: CostOutput,
    link_frames: Vec<Frame>,
}

/// Reusable joint-space and Cartesian trajectory optimizer.
pub struct TrajOptSolver {
    kinematics: Kinematics,
    cfg: TrajOptConfig,
    cspace: StateCSpaceCost,
    pose_cost: ToolPoseCost,
    scene_collision: SceneCollisionCost,
    self_collision: Option<SelfCollisionCost>,
    scene: Option<Arc<Scene>>,
    lower: Vec<f32>,
    upper: Vec<f32>,
    ik: IkSolver,
    dynamics: Dynamics,
    time_opt: Option<TimeOptSolver>,
    sphere_columns: Vec<Vec<(usize, usize)>>,
    optimizer: Option<LbfgsB>,
    optimizer_workspace: Option<LbfgsBWorkspace>,
    optimizer_scratch: Option<OptimizerScratch>,
    /// Optimizer problems of the last solve; see [`TrajOptSolver::problem_batch_size`].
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
        cfg.validate().map_err(TrajOptError::InvalidConfig)?;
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
            Bounds::new("trajopt.position", lower.clone(), upper.clone())?,
            Bounds::symmetric("trajopt.velocity", &velocity)?,
            Bounds::symmetric("trajopt.acceleration", &acceleration)?,
            Bounds::symmetric("trajopt.jerk", &jerk)?,
            Bounds::symmetric("trajopt.effort", &effort)?,
        )?;
        // Upstream STATE c-space cost: five bound components with the
        // trajectory YAML's weights, activation, and l2 regularization, retimed
        // weights enabled. The terminal joint target rides on the position row
        // with a zero non-terminal factor, so it still acts on the terminal
        // dense sample only. Below, the solver scales the bound weights by
        // `cspace_weight` (default 1.0 leaves the upstream values) and leaves
        // the effort/energy terms inactive because the dense pass has no torque.
        let state_weights = if cfg.cspace_state {
            STATE_CSPACE_WEIGHTS.map(|weight| weight * cfg.cspace_weight)
        } else {
            // Position-only compatibility mode: one active bound component and
            // zero l2, which reproduces the previous position c-space cost and
            // leaves the velocity/acceleration/jerk cotangents exactly zero.
            [cfg.cspace_weight, 0.0, 0.0, 0.0, 0.0]
        };
        // The terminal target rides on the position row, so it is scaled by the
        // same position-bound weight class; otherwise the upstream l2 terms
        // (velocity 1e3·dt, acceleration 1e4·dt^2) drown it and a redundant arm
        // stops at the wrong configuration. `cspace_target_weight` (default 1.0)
        // is the multiplier on that position scale and zero disables it.
        let target_weight = if cfg.cspace_state {
            cfg.cspace_target_weight * STATE_CSPACE_WEIGHTS[0]
        } else {
            cfg.cspace_target_weight
        };
        let activation = if cfg.cspace_state {
            STATE_CSPACE_ACTIVATION
        } else {
            [0.02; 5]
        };
        let mut cspace_cfg = CSpaceCostCfg::new(
            CSpaceCostType::State,
            &state_weights,
            &activation,
            joint_limits,
        )?
        .with_cspace_target_weight(target_weight)
        .with_cspace_non_terminal_weight_factor(0.0)
        .with_compute_effort(false);
        cspace_cfg.squared_l2_regularization_weight = if cfg.cspace_state {
            state_l2_weights(cfg.knot_dt).to_vec()
        } else {
            vec![0.0; 5]
        };
        cspace_cfg.retime_weights = true;
        cspace_cfg.retime_regularization_weights = true;
        let cspace = StateCSpaceCost::new(cspace_cfg)?;
        let tool_frames = kinematics.tool_frames().to_vec();
        let pose_cost = ToolPoseCost::new(ToolPoseCostCfg::rigid(
            &[cfg.pose_weight, cfg.pose_weight],
            tool_frames,
        )?)?;
        let scene_collision = SceneCollisionCost::new(SceneCollisionCostCfg::new(
            &[cfg.collision_weight],
            cfg.collision_margin,
        )?)?;
        // Register the self-collision term through the cost-manager
        // configuration so its weight, activation defaults, and the
        // sphere-less-model skip rule are the ones the manager owns. The
        // manager itself is only a registration/validation surface here: the
        // hot path needs an allocation-free `forward_into`, so the evaluation
        // cost is rebuilt from the same `SelfCollisionCostCfg` the manager
        // registered. A model without spheres registers the term disabled and
        // this solver stores no self-collision cost at all.
        let self_collision_cfg = SelfCollisionCostCfg::new(&[cfg.self_collision_weight], 1)?;
        let manager_cfg = RobotCostManagerCfg {
            self_collision_cfg: Some(self_collision_cfg.clone()),
            ..RobotCostManagerCfg::default()
        };
        let manager = manager_cfg.build(Some(kinematics.model()), false)?;
        let self_collision_enabled = manager
            .get("self_collision")
            .is_some_and(|component| component.is_enabled());
        let self_collision = if self_collision_enabled {
            Some(SelfCollisionCost::new(
                kinematics.model(),
                self_collision_cfg,
            )?)
        } else {
            None
        };
        let ik = IkSolver::new(kinematics.clone(), IkSolverCfg::default())?;
        let dof = lower.len();
        let controls = cfg.trajectory_steps + 1;
        let dynamics = Dynamics::new(kinematics.model().clone())
            .map_err(|error| TrajOptError::Kinematics(error.to_string()))?;
        let time_opt = if cfg.retime {
            let effort_lower = effort.iter().map(|value| -*value).collect::<Vec<_>>();
            let limits =
                TimeOptLimits::new(&velocity, &acceleration, &jerk, &effort_lower, &effort)?;
            let config = TimeOptConfig::new(controls, 1, dof)?.with_reference(true)?;
            Some(TimeOptSolver::new(config, limits)?)
        } else {
            None
        };
        let samples = cfg.max_samples().map_err(TrajOptError::InvalidConfig)?;
        let sphere_count = kinematics.num_spheres();
        let sphere_columns = sphere_joint_columns(kinematics.model());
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
        let interior = controls.saturating_sub(2);
        let parameter_len = interior
            .checked_mul(dof)
            .ok_or(TrajOptError::InvalidConfig(
                "the parameter layout overflows usize",
            ))?;
        let mut parameter_lower = Vec::with_capacity(parameter_len);
        let mut parameter_upper = Vec::with_capacity(parameter_len);
        for _ in 0..interior {
            parameter_lower.extend_from_slice(&lower);
            parameter_upper.extend_from_slice(&upper);
        }
        let optimizer_config = LbfgsConfig {
            max_iters: cfg.initial_max_iters.saturating_add(cfg.finetune_max_iters),
            relative_cost_tolerance: cfg.cost_tolerance,
            ..LbfgsConfig::default()
        };
        let history = optimizer_config.history;
        let optimizer = LbfgsB::new(optimizer_config, parameter_len)
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?;
        let optimizer_workspace = LbfgsBWorkspace::new(parameter_len, history)
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?;
        let optimizer_scratch = OptimizerScratch {
            controls: vec![0.0; controls * dof],
            position_gradient: vec![0.0; samples * dof],
            velocity_gradient: vec![0.0; samples * dof],
            acceleration_gradient: vec![0.0; samples * dof],
            jerk_gradient: vec![0.0; samples * dof],
            control_gradient: vec![0.0; controls * dof],
            parameters: vec![0.0; parameter_len],
            parameter_gradient: vec![0.0; parameter_len],
            lower: parameter_lower,
            upper: parameter_upper,
            best_controls: vec![0.0; controls * dof],
        };
        let workspace = TrajOptWorkspace {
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
            cspace: CostOutput::new(
                Tensor::zeros(&[1, samples])?,
                CostGradient {
                    position: Some(Tensor::zeros(&[1, samples, dof])?),
                    velocity: Some(Tensor::zeros(&[1, samples, dof])?),
                    acceleration: Some(Tensor::zeros(&[1, samples, dof])?),
                    jerk: Some(Tensor::zeros(&[1, samples, dof])?),
                    torque: Some(Tensor::zeros(&[1, samples, dof])?),
                    ..CostGradient::default()
                },
            ),
            scene: CostOutput::zeros(&[1, samples], &[1, samples, sphere_count, 4])?,
            pose: ToolPoseOutput::zeros(1, samples, kinematics.tool_frames().len())?,
            cspace_defaults: StateCSpaceWorkspace::new(1, samples, dof)?,
            target_position: Tensor::zeros(&[1, dof])?,
            state_dt: vec![0.0],
            self_collision: CostOutput::zeros(&[1, samples], &[1, samples, sphere_count, 4])?,
            link_frames: link_frame_scratch(&kinematics),
        };
        Ok(Self {
            kinematics,
            cfg,
            cspace,
            pose_cost,
            scene_collision,
            self_collision,
            scene: None,
            lower,
            upper,
            ik,
            dynamics,
            time_opt,
            sphere_columns,
            optimizer: Some(optimizer),
            optimizer_workspace: Some(optimizer_workspace),
            optimizer_scratch: Some(optimizer_scratch),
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

    /// The owned c-space term.
    ///
    /// Its [`curobo_cost::CSpaceCostCfg`] is the one the objective evaluates, so
    /// a caller can rebuild the same term to check the solver's cost split.
    pub fn cspace_cost(&self) -> &StateCSpaceCost {
        &self.cspace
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
        self.pose_cost = ToolPoseCost::new(next)?;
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
            update.validate()?;
            criteria[index] = update.clone();
        }
        self.ik
            .update_tool_pose_criteria(updates)
            .map_err(|error| TrajOptError::Ik(format!("{error:?}")))?;
        self.pose_cost = ToolPoseCost::new(ToolPoseCostCfg {
            base: self.pose_cost.cfg().base.clone(),
            tool_frames,
            criteria,
        })?;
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
        })?;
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
    pub const fn problem_batch_size(&self) -> usize {
        self.last_problem_batch_size
    }

    /// Replay the owned IK seed window from its first sample.
    pub fn reset_seed(&mut self) {
        self.ik.reset_seed();
    }

    /// Replace the world scene while keeping collision buffers and seeds.
    ///
    /// The replacement must fit the capacity declared by
    /// [`TrajOptConfig::scene_capacity`]; a larger world is rejected before the
    /// current world is touched, so a failed update leaves the previous scene
    /// active.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::InvalidInput`] when any obstacle category of the
    /// replacement exceeds the configured capacity.
    pub fn update_world(&mut self, scene: Scene) -> Result<(), TrajOptError> {
        let requested = scene.capacity();
        let allowed = self.cfg.scene_capacity;
        if !capacity_fits(requested, allowed) {
            return Err(TrajOptError::InvalidInput(
                "scene capacity exceeds the configured scene capacity",
            ));
        }
        self.scene = Some(Arc::new(scene));
        self.reset_seed();
        Ok(())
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
        let dof = self.kinematics.dof();
        for (joint, value) in goal_values.iter().enumerate() {
            if *value < self.lower[joint] || *value > self.upper[joint] {
                return Ok(TrajOptResult::no_solution_for(
                    NoSolutionFailure::GoalOutsideLimits { joint },
                ));
            }
        }
        let goal_state = JointState::from_position(
            Tensor::new(&[1, dof], goal_values.clone())?,
            Some(self.kinematics.joint_names().to_vec()),
        )?;
        let goal_pose = self.goal_tool_pose(&goal_state)?;
        let path = self.optimize_path(&start_values, &goal_values, &goal_pose)?;
        if let Some(detail) = path.optimizer_error {
            return Ok(TrajOptResult::no_solution_for(
                NoSolutionFailure::OptimizerExhausted {
                    iterations: path.iterations,
                    detail,
                },
            ));
        }
        if !path.value.feasible || path.value.collision_cost > 0.0 {
            return Ok(TrajOptResult::no_solution_for(
                NoSolutionFailure::CollisionMargin,
            ));
        }
        let dof = self.kinematics.dof();
        let knot_count = self.cfg.trajectory_steps + 1;
        let controls = Tensor::new(
            &[1, knot_count, dof],
            self.optimizer_scratch
                .as_ref()
                .ok_or(TrajOptError::Internal(
                    "the optimizer scratch is unavailable",
                ))?
                .controls
                .clone(),
        )?;
        // Retiming replaces the uniform knot schedule with TimeOpt's own time
        // table when `retime` is active. A rejected path is a typed error, not a
        // silent fallback: the caller must see that the retimed solve failed.
        let (positions, samples, dt, duration, time_opt_timing) = if self.cfg.retime {
            let time_opt = self
                .time_opt
                .as_ref()
                .ok_or(TrajOptError::Internal("the retiming solver is unavailable"))?;
            let velocity = start.velocity().map(|tensor| tensor.data());
            let acceleration = start.acceleration().map(|tensor| tensor.data());
            let start_states = start_values
                .iter()
                .enumerate()
                .map(|(joint, position)| BoundaryState {
                    position: *position,
                    velocity: velocity
                        .and_then(|values| values.get(joint))
                        .copied()
                        .unwrap_or(0.0),
                    acceleration: acceleration
                        .and_then(|values| values.get(joint))
                        .copied()
                        .unwrap_or(0.0),
                    jerk: 0.0,
                })
                .collect::<Vec<_>>();
            let knot_dt = [self.cfg.knot_dt];
            let request = TimeOptRequest {
                controls: &controls,
                start: &start_values,
                goal: &goal_values,
                start_state: Some(&start_states),
                knot_dt: Some(&knot_dt),
                dynamics: &self.dynamics,
            };
            let output = time_opt.retime(&request)?;
            let timing = TimeOptTiming::new(output.timing().clone(), output.time().clone())?;
            let (positions, samples, dt, duration) = self.timed_positions(&controls, &timing)?;
            (positions, samples, dt, duration, Some(timing))
        } else {
            let positions = self.dense_positions(&controls)?;
            let plan = self.plan_for(&controls, self.cfg.max_dt)?;
            let samples = plan.samples();
            let dt = plan.dt().ok_or(TrajOptError::Trajectory(
                "the dense plan has no uniform time step".to_owned(),
            ))?;
            (
                positions,
                samples,
                dt,
                (samples.saturating_sub(1)) as f32 * dt,
                None,
            )
        };
        let terminal = samples.saturating_sub(1);
        let joint_goal_error = positions
            .data()
            .get(terminal * dof..(terminal + 1) * dof)
            .map_or(f32::INFINITY, |row| {
                row.iter()
                    .zip(goal_values.iter())
                    .map(|(value, target)| (value - target).abs())
                    .fold(0.0f32, f32::max)
            });
        Ok(TrajOptResult {
            success: true,
            cost: path.value.cost,
            cspace_cost: path.value.cspace_cost,
            collision_cost: path.value.collision_cost,
            self_collision_cost: path.value.self_collision_cost,
            pose_cost: path.value.pose_cost,
            position_error: path.value.position_error,
            rotation_error: path.value.rotation_error,
            joint_goal_error,
            goal: TrajectoryGoal::Joint,
            position_tolerance: self.cfg.position_tolerance,
            rotation_tolerance: self.cfg.rotation_tolerance,
            duration,
            valid_steps: samples,
            total_steps: samples,
            dt,
            iterations: path.iterations,
            knot_dt: self.cfg.knot_dt,
            joint_names: self.kinematics.joint_names().to_vec(),
            positions: Some(positions),
            control_points: Some(controls),
            time_opt_timing,
            seeds: path.seeds,
            failure: None,
            reason: None,
        })
    }

    /// Optimize a joint-space path into caller-owned buffers.
    ///
    /// The solver reuses its spline, interpolation, and cost buffers. A warmed
    /// call performs no heap allocation as long as `positions` has enough
    /// capacity for the dense trajectory.
    ///
    /// The zero-allocation contract holds **at `num_seeds == 1`**: that path
    /// reuses the optimizer workspace and allocates nothing, while
    /// `num_seeds > 1` allocates the per-seed summary vector. This path also
    /// keeps uniform knot timing even when [`TrajOptConfig::retime`] is true:
    /// `TimeOptSolver::retime` allocates per request. Retiming is applied by the
    /// allocating [`Self::solve_cspace`] and [`Self::solve_pose`] paths.
    pub fn solve_cspace_values(
        &mut self,
        start: &[f32],
        goal: &[f32],
        goal_pose: &GoalToolPose,
        positions: &mut Vec<f32>,
        scratch: &mut TrajOptScratch<'_>,
    ) -> Result<bool, TrajOptError> {
        let TrajOptScratch {
            dt,
            cost,
            duration,
            iterations,
        } = &mut *scratch;
        self.last_problem_batch_size = 1;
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
        let path = self.optimize_path(start, goal, goal_pose)?;
        if path.optimizer_error.is_some() || !path.value.feasible || path.value.collision_cost > 0.0
        {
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
        **cost = path.value.cost;
        **duration = (samples.saturating_sub(1)) as f32 * actual_dt;
        **iterations = path.iterations;
        Ok(true)
    }

    /// Build the terminal tool goal of a joint goal configuration.
    /// Goal tool pose of one joint configuration, one pose per tool frame.
    ///
    /// The pose cost compares every configured tool frame against its own goal
    /// pose. A joint goal therefore has to forward-kinematics the whole
    /// `[1, 1, links, *]` tool-pose layout, not reuse frame 0 for every frame:
    /// on a robot with several tool frames that would silently ask the others
    /// to reach frame 0's pose.
    ///
    /// The returned goal has one batch row, one horizon step, one goal set, and
    /// the model tool-frame order.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::Kinematics`] when forward kinematics rejects the
    /// state or its tool poses have the wrong layout, and the typed
    /// value-construction errors of the pose tensors.
    pub fn goal_tool_pose(&self, goal: &JointState) -> Result<GoalToolPose, TrajOptError> {
        let state = self
            .kinematics
            .forward(goal)
            .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
        let tool = state.tool_poses();
        let position = tool.position();
        let quaternion = tool.quaternion();
        let links = self.kinematics.tool_frames().len();
        let position_shape = position.shape();
        let quaternion_shape = quaternion.shape();
        if position_shape != [1, 1, links, 3] || quaternion_shape != [1, 1, links, 4] {
            return Err(TrajOptError::Kinematics(
                "tool poses have the wrong [1, 1, links, *] layout".to_owned(),
            ));
        }
        let positions = position.data();
        let quaternions = quaternion.data();
        let mut entries = Vec::with_capacity(links);
        for link in 0..links {
            let pose = Pose::new(
                Tensor::new(&[1, 3], positions[link * 3..link * 3 + 3].to_vec())?,
                Tensor::new(&[1, 4], quaternions[link * 4..link * 4 + 4].to_vec())?,
            )?;
            entries.push((self.kinematics.tool_frames()[link].clone(), pose));
        }
        Ok(GoalToolPose::from_poses(&entries, 1)?)
    }

    /// Optimize the interior control rows of the seeded linear polygon.
    ///
    /// The interior rows are the free variable, bounded by the per-joint limits
    /// and descending on the total dense cost including the terminal tool-pose
    /// term. `goal_pose` is borrowed, so the warmed path builds no goal and
    /// allocates nothing. On return the optimized polygon is in the optimizer
    /// scratch and the solver's dense workspace holds its final samples.
    fn optimize_path(
        &mut self,
        start: &[f32],
        goal: &[f32],
        goal_pose: &GoalToolPose,
    ) -> Result<OptimizedPath, TrajOptError> {
        let dof = self.kinematics.dof();
        let knot_count = self.cfg.trajectory_steps + 1;
        if start.len() != dof || goal.len() != dof {
            return Err(TrajOptError::InvalidInput(
                "start and goal must be one state in joint order",
            ));
        }
        let num_seeds = self.cfg.num_seeds.max(1);
        // The optimizer state is taken out so the objective can borrow the
        // solver. Every return below either restores what was taken or leaves
        // the solver exactly as it was, so a failed request can never wedge a
        // later solve.
        let mut optimizer = match self.optimizer.take() {
            Some(value) => value,
            None => {
                return Err(TrajOptError::Internal(
                    "the bounded optimizer state is unavailable",
                ));
            }
        };
        let mut workspace = match self.optimizer_workspace.take() {
            Some(value) => value,
            None => {
                self.optimizer = Some(optimizer);
                return Err(TrajOptError::Internal(
                    "the bounded optimizer workspace is unavailable",
                ));
            }
        };
        let mut scratch = match self.optimizer_scratch.take() {
            Some(value) => value,
            None => {
                self.optimizer = Some(optimizer);
                self.optimizer_workspace = Some(workspace);
                return Err(TrajOptError::Internal(
                    "the optimizer scratch is unavailable",
                ));
            }
        };
        // Best seed so far: cost, feasibility, accepted iterations, seed index,
        // and the optimizer failure that seed reported, if any.
        let mut chosen: Option<(f32, bool, usize, usize, Option<String>)> = None;
        let mut seeds = (num_seeds > 1).then(|| Vec::with_capacity(num_seeds));
        for seed in 0..num_seeds {
            {
                fill_seed_controls(&mut scratch.controls, start, goal, knot_count, dof, seed);
                for row in 0..knot_count - 2 {
                    let source = (row + 1) * dof;
                    scratch.parameters[row * dof..(row + 1) * dof]
                        .copy_from_slice(&scratch.controls[source..source + dof]);
                }
                let mut seed_iterations = 0usize;
                let mut seed_error: Option<String> = None;
                for _ in 0..self.cfg.outer_iterations.max(1) {
                    let mut objective = SolverObjective {
                        solver: self,
                        goal: goal_pose,
                        start,
                        end: goal,
                        target: goal,
                        controls: &mut scratch.controls,
                        position_gradient: &mut scratch.position_gradient,
                        velocity_gradient: &mut scratch.velocity_gradient,
                        acceleration_gradient: &mut scratch.acceleration_gradient,
                        jerk_gradient: &mut scratch.jerk_gradient,
                        control_gradient: &mut scratch.control_gradient,
                    };
                    match optimizer.minimize_with_workspace(
                        &mut objective,
                        &mut scratch.parameters,
                        &scratch.lower,
                        &scratch.upper,
                        &mut workspace,
                    ) {
                        Ok(outcome) => {
                            seed_iterations += outcome.iterations;
                            if outcome.converged || outcome.iterations == 0 {
                                break;
                            }
                        }
                        Err(error) => {
                            seed_error = Some(error.to_string());
                            break;
                        }
                    }
                }
                for row in 0..knot_count - 2 {
                    let target = (row + 1) * dof;
                    scratch.controls[target..target + dof]
                        .copy_from_slice(&scratch.parameters[row * dof..(row + 1) * dof]);
                }
                // Report the seed's evaluated cost even when its optimizer
                // failed: the value is still a diagnostic, the error ranks it
                // as the chosen seed only when nothing better exists.
                let evaluated = self.evaluate_objective(
                    &scratch.controls,
                    goal_pose,
                    goal,
                    &mut scratch.position_gradient,
                    &mut scratch.velocity_gradient,
                    &mut scratch.acceleration_gradient,
                    &mut scratch.jerk_gradient,
                    &mut scratch.control_gradient,
                    &mut scratch.parameter_gradient,
                );
                let value = match evaluated {
                    Ok(value) => value,
                    Err(error) => {
                        self.optimizer = Some(optimizer);
                        self.optimizer_workspace = Some(workspace);
                        self.optimizer_scratch = Some(scratch);
                        return Err(error);
                    }
                };
                let feasible = value.feasible;
                let better = chosen
                    .as_ref()
                    .is_none_or(|(cost, best, _, _, best_error)| {
                        seed_is_better(
                            value.cost,
                            feasible,
                            seed_error.as_deref(),
                            *cost,
                            *best,
                            best_error.as_deref(),
                        )
                    });
                if better {
                    chosen = Some((value.cost, feasible, seed_iterations, seed, seed_error));
                    scratch.best_controls.copy_from_slice(&scratch.controls);
                }
                if let Some(summaries) = seeds.as_mut() {
                    summaries.push(TrajOptSeed {
                        index: seed,
                        cost: value.cost,
                        feasible,
                        iterations: seed_iterations,
                    });
                }
            }
        }
        let (_, _, iterations, _, optimizer_error) =
            chosen.ok_or(TrajOptError::Internal("no trajectory seed ran"))?;
        scratch.controls.copy_from_slice(&scratch.best_controls);
        let value = self.evaluate_objective(
            &scratch.controls,
            goal_pose,
            goal,
            &mut scratch.position_gradient,
            &mut scratch.velocity_gradient,
            &mut scratch.acceleration_gradient,
            &mut scratch.jerk_gradient,
            &mut scratch.control_gradient,
            &mut scratch.parameter_gradient,
        );
        self.optimizer = Some(optimizer);
        self.optimizer_workspace = Some(workspace);
        self.optimizer_scratch = Some(scratch);
        let value = value?;
        Ok(OptimizedPath {
            value,
            iterations,
            optimizer_error,
            seeds,
        })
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
        self.last_problem_batch_size = 1;
        if !ik.success().first().copied().unwrap_or(false) {
            return Ok(TrajOptResult::no_solution_for(
                NoSolutionFailure::UnreachableGoal,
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
        let mut result = self.solve_cspace(start, &goal_state)?;
        result.goal = TrajectoryGoal::Pose;
        Ok(result)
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
        let goal_pose = self.goal_tool_pose(goal)?;
        let target = self.joint_vector(seed, "goal")?;
        self.evaluate_seed_goal(start, seed, &goal_pose, &target)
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
        let mut requested = max_dt.min(result.knot_dt);
        if !requested.is_finite() || requested <= 0.0 {
            return Err(TrajOptError::InvalidInput(
                "refined time step must be finite and positive",
            ));
        }
        let mut dt = requested;
        for _ in 0..self.cfg.finetune_max_iters {
            let plan = self.plan_for(controls, requested)?;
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
        let plan = InterpolationPlan::new(&spline, InterpolationRequest::new(max_dt))?;
        let mut buffer = plan.allocate()?;
        let mut workspace = InterpolationWorkspace::new(plan.dof())?;
        interpolate_into(&spline, plan, &mut buffer, &mut workspace)?;
        buffer
            .into_joint_state(Some(self.kinematics.joint_names().to_vec()))
            .map_err(TrajOptError::from)
    }

    /// Time step used by the dense interpolation of a control polygon.
    ///
    /// `max_dt` is refined down to the step the interpolation plan actually
    /// produces, clamped by the finetune iteration budget.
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
            let plan = InterpolationPlan::new(&spline, InterpolationRequest::new(requested))?;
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
        let plan = self.plan_for(controls, max_dt)?;
        let mut buffer = plan
            .allocate()
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let mut workspace = InterpolationWorkspace::new(plan.dof())
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let spline = self.spline(controls, result.knot_dt)?;
        interpolate_into(&spline, plan, &mut buffer, &mut workspace)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let state = buffer
            .into_joint_state(Some(result.joint_names().to_vec()))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        Ok(state)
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
                values.push(from + alpha * (goal[index] - from));
            }
        }
        Tensor::new(&[1, count, start.len()], values)
            .expect("the linear control layout is validated at construction")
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

    /// Dense positions on a retimed schedule, honoring `max_dt`.
    ///
    /// Returns the positions, the sample count, the physical interval between
    /// dense samples, and the retimed duration. A stationary retimed path has
    /// no interval and one sample, exactly as `InterpolationPlan` documents.
    fn timed_positions(
        &self,
        controls: &Tensor,
        timing: &TimeOptTiming,
    ) -> Result<(Tensor, usize, f32, f32), TrajOptError> {
        let spline = SplineTrajectory::new(
            controls.clone(),
            self.kinematics.joint_names().to_vec(),
            TrajectoryTiming::TimeOpt(timing.clone()),
        )?;
        let plan = InterpolationPlan::new(&spline, InterpolationRequest::new(self.cfg.max_dt))
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?;
        let mut buffer = plan
            .allocate()
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?;
        let mut workspace = InterpolationWorkspace::new(plan.dof())
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?;
        interpolate_into(&spline, plan, &mut buffer, &mut workspace)
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?;
        let samples = plan.samples();
        let duration = plan.duration();
        let dt = plan.dt().unwrap_or(0.0);
        let positions = buffer
            .into_joint_state(None)
            .map_err(|error| TrajOptError::Trajectory(error.to_string()))?
            .position()
            .clone();
        Ok((positions, samples, dt, duration))
    }

    /// Dense position/velocity/acceleration/jerk buffer of one polygon.
    fn dense_state_buffer(&self, controls: &Tensor) -> Result<JointStateBuffer, TrajOptError> {
        let plan = self.plan_for(controls, self.cfg.max_dt)?;
        let mut buffer = plan
            .allocate()
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let mut workspace = InterpolationWorkspace::new(plan.dof())
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        let spline = self.spline(controls, self.cfg.knot_dt)?;
        interpolate_into(&spline, plan, &mut buffer, &mut workspace)
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        Ok(buffer)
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
        buffer: &JointStateBuffer,
        goal: Option<&GoalToolPose>,
        target: Option<&[f32]>,
    ) -> Result<PathMetrics, TrajOptError> {
        let shape = buffer.position().shape();
        let (_batch, samples, dof) = (shape[0], shape[1], shape[2]);
        let dt = buffer
            .dt()
            .and_then(|tensor| tensor.data().first().copied())
            .unwrap_or(0.0);
        let state_dt = [dt];
        let target_row = target.map(|values| {
            Tensor::new(&[1, dof], values.to_vec()).expect("the target row layout is valid")
        });
        let mut inputs = StateCSpaceInputs::new(
            buffer.position(),
            buffer.velocity(),
            buffer.acceleration(),
            buffer.jerk(),
            &state_dt,
        );
        if let Some(row) = target_row.as_ref() {
            inputs = inputs.with_target(row, &[0]);
        }
        let cspace = self.cspace.forward(&inputs)?;
        let cspace_cost = cspace.value.data().iter().copied().sum::<f32>();
        let needs_state = goal.is_some() || self.scene.is_some() || self.self_collision.is_some();
        let state = if needs_state {
            let joint_state = JointState::from_position(buffer.position().clone(), None)
                .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
            let state = self
                .kinematics
                .forward(&joint_state)
                .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
            Some(state)
        } else {
            None
        };
        let mut collision_cost = 0.0f32;
        if let (Some(scene), Some(state)) = (self.scene.as_deref(), state.as_ref()) {
            let collision = self
                .scene_collision
                .forward(scene, state.robot_spheres(), None)?;
            collision_cost = collision.value.data().iter().copied().sum::<f32>();
        }
        let mut self_collision_cost = 0.0f32;
        if let (Some(cost), Some(state)) = (self.self_collision.as_mut(), state.as_ref()) {
            let collision = cost.forward(state.robot_spheres())?;
            self_collision_cost = collision.value.data().iter().copied().sum::<f32>();
        }
        let mut pose_cost = 0.0f32;
        let mut position_error = 0.0f32;
        let mut rotation_error = 0.0f32;
        if let (Some(goal), Some(state)) = (goal, state.as_ref()) {
            let output = self
                .pose_cost
                .forward(state.tool_poses(), goal, &[0], None)?;
            pose_cost = output.output.value.data().iter().copied().sum::<f32>();
            let links = self.kinematics.tool_frames().len();
            position_error = output
                .position_distance
                .data()
                .iter()
                .skip((samples - 1) * links)
                .take(links)
                .copied()
                .fold(0.0f32, f32::max);
            rotation_error = output
                .rotation_distance
                .data()
                .iter()
                .skip((samples - 1) * links)
                .take(links)
                .copied()
                .fold(0.0f32, f32::max);
        }
        let total = cspace_cost + collision_cost + self_collision_cost + pose_cost;
        Ok(PathMetrics {
            total,
            cspace_cost,
            collision_cost,
            self_collision_cost,
            pose_cost,
            position_error,
            rotation_error,
            feasible: collision_cost <= 0.0 && self_collision_cost <= 0.0 && total.is_finite(),
        })
    }

    /// Evaluate the dense cost of `controls` and its knot-space gradient.
    ///
    /// This is the analytic companion of [`Self::path_cost`]: it rebuilds the
    /// same spline, samples it on the same `max_dt` grid with the same
    /// `SplineTrajectory` path, evaluates the same STATE c-space,
    /// scene-collision, self-collision, and tool-pose terms in the same order,
    /// and then back-propagates every per-sample cotangent through the cubic
    /// basis rows to the control polygon. Position, velocity, acceleration, and
    /// jerk rows all contribute; the retimed schedule is applied after the
    /// solve, so the cotangents here use the uniform `knot_dt` of the spline
    /// this objective samples.
    ///
    /// # Errors
    ///
    /// Returns a typed error for a control layout that does not match the
    /// solver, a scratch buffer that is too small, or a rejected cost or
    /// kinematics evaluation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_objective(
        &mut self,
        controls: &[f32],
        goal: &GoalToolPose,
        target: &[f32],
        position_gradient: &mut [f32],
        velocity_gradient: &mut [f32],
        acceleration_gradient: &mut [f32],
        jerk_gradient: &mut [f32],
        control_gradient: &mut [f32],
        parameter_gradient: &mut [f32],
    ) -> Result<TrajectoryObjectiveValue, TrajOptError> {
        let dof = self.kinematics.dof();
        let knot_count = self.cfg.trajectory_steps + 1;
        let control_len = knot_count
            .checked_mul(dof)
            .ok_or(TrajOptError::InvalidConfig(
                "the control layout overflows usize",
            ))?;
        if controls.len() != control_len {
            return Err(TrajOptError::InvalidInput(
                "controls must hold one row per spline control point",
            ));
        }
        if control_gradient.len() != control_len {
            return Err(TrajOptError::InvalidInput(
                "the control gradient must hold one row per spline control point",
            ));
        }
        let parameter_len =
            knot_count
                .saturating_sub(2)
                .checked_mul(dof)
                .ok_or(TrajOptError::InvalidConfig(
                    "the parameter layout overflows usize",
                ))?;
        if parameter_gradient.len() != parameter_len {
            return Err(TrajOptError::InvalidInput(
                "the parameter gradient must hold the interior control rows",
            ));
        }
        if target.len() != dof {
            return Err(TrajOptError::InvalidInput(
                "the c-space target must be one state in joint order",
            ));
        }
        {
            let points = self.workspace.spline.control_points_mut();
            points.resize(&[1, knot_count, dof], 0.0)?;
            points.data_mut().copy_from_slice(controls);
        }
        let samples = self.dense_scratch()?;
        let sample_len = samples.checked_mul(dof).ok_or(TrajOptError::InvalidConfig(
            "the sample layout overflows usize",
        ))?;
        for (what, buffer) in [
            ("position", &*position_gradient),
            ("velocity", &*velocity_gradient),
            ("acceleration", &*acceleration_gradient),
            ("jerk", &*jerk_gradient),
        ] {
            if buffer.len() < sample_len {
                return Err(TrajOptError::InvalidInput(match what {
                    "position" => "the position gradient scratch is too small",
                    "velocity" => "the velocity gradient scratch is too small",
                    "acceleration" => "the acceleration gradient scratch is too small",
                    _ => "the jerk gradient scratch is too small",
                }));
            }
        }

        let TrajOptSolver {
            cfg,
            kinematics,
            cspace: cspace_cost,
            pose_cost,
            scene_collision,
            self_collision: self_collision_term,
            scene: world,
            sphere_columns,
            workspace,
            ..
        } = self;
        let TrajOptWorkspace {
            buffer,
            dense_state,
            fk_state,
            fk_workspace,
            spline,
            cspace: cspace_output,
            scene: scene_output,
            pose,
            cspace_defaults,
            target_position,
            state_dt,
            self_collision: self_output,
            link_frames,
            ..
        } = workspace;
        let samples = buffer.position().shape()[1];
        let sample_len = samples * dof;
        let position = &mut position_gradient[..sample_len];
        let velocity = &mut velocity_gradient[..sample_len];
        let acceleration = &mut acceleration_gradient[..sample_len];
        let jerk = &mut jerk_gradient[..sample_len];

        cspace_output.value.resize(&[1, samples], 0.0)?;
        for (what, gradient) in [
            ("position", &mut cspace_output.gradient.position),
            ("velocity", &mut cspace_output.gradient.velocity),
            ("acceleration", &mut cspace_output.gradient.acceleration),
            ("jerk", &mut cspace_output.gradient.jerk),
            ("torque", &mut cspace_output.gradient.torque),
        ] {
            gradient
                .as_mut()
                .ok_or(TrajOptError::InvalidInput(match what {
                    "position" => "the c-space output has no position gradient",
                    "velocity" => "the c-space output has no velocity gradient",
                    "acceleration" => "the c-space output has no acceleration gradient",
                    "jerk" => "the c-space output has no jerk gradient",
                    _ => "the c-space output has no torque gradient",
                }))?
                .resize(&[1, samples, dof], 0.0)?;
        }
        cspace_defaults.resize(1, samples, dof)?;
        dense_state.position_mut().resize(&[1, samples, dof], 0.0)?;
        dense_state
            .position_mut()
            .data_mut()
            .copy_from_slice(buffer.position().data());
        fk_state.resize(1, samples)?;
        kinematics
            .forward_into(fk_state, fk_workspace, dense_state)
            .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
        let dt = buffer
            .dt()
            .and_then(|tensor| tensor.data().first().copied())
            .unwrap_or(0.0);
        state_dt[0] = dt;
        target_position.data_mut().copy_from_slice(target);
        cspace_cost.forward_into(
            cspace_output,
            &StateCSpaceInputs::new(
                buffer.position(),
                buffer.velocity(),
                buffer.acceleration(),
                buffer.jerk(),
                state_dt,
            )
            .with_target(target_position, &[0]),
            cspace_defaults,
        )?;
        let cspace_cost = cspace_output.value.data().iter().copied().sum::<f32>();
        position.copy_from_slice(
            cspace_output
                .gradient
                .position
                .as_ref()
                .ok_or(TrajOptError::InvalidInput(
                    "the c-space output has no position gradient",
                ))?
                .data(),
        );
        velocity.copy_from_slice(
            cspace_output
                .gradient
                .velocity
                .as_ref()
                .ok_or(TrajOptError::InvalidInput(
                    "the c-space output has no velocity gradient",
                ))?
                .data(),
        );
        acceleration.copy_from_slice(
            cspace_output
                .gradient
                .acceleration
                .as_ref()
                .ok_or(TrajOptError::InvalidInput(
                    "the c-space output has no acceleration gradient",
                ))?
                .data(),
        );
        jerk.copy_from_slice(
            cspace_output
                .gradient
                .jerk
                .as_ref()
                .ok_or(TrajOptError::InvalidInput(
                    "the c-space output has no jerk gradient",
                ))?
                .data(),
        );

        let mut collision_cost = 0.0f32;
        if let Some(world) = world.as_deref() {
            let spheres = kinematics.num_spheres();
            scene_output.value.resize(&[1, samples], 0.0)?;
            scene_output
                .gradient
                .spheres
                .as_mut()
                .ok_or(TrajOptError::InvalidInput(
                    "the scene output has no sphere gradient",
                ))?
                .resize(&[1, samples, spheres, 4], 0.0)?;
            scene_collision.forward_into(scene_output, world, fk_state.robot_spheres(), None)?;
            collision_cost = scene_output.value.data().iter().copied().sum::<f32>();
            let points = fk_state.robot_spheres().data();
            let cotangent = scene_output
                .gradient
                .spheres
                .as_ref()
                .ok_or(TrajOptError::InvalidInput(
                    "the scene output has no sphere gradient",
                ))?
                .data();
            let links = kinematics.model().links().len();
            for sample in 0..samples {
                link_frames_into(fk_state.link_poses(), links, link_frames, sample)
                    .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
                let span = sample * spheres * 4..(sample + 1) * spheres * 4;
                chain_spheres(
                    &mut position[sample * dof..(sample + 1) * dof],
                    &points[span.clone()],
                    &cotangent[span],
                    link_frames,
                    kinematics.model(),
                    sphere_columns,
                )
                .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
            }
        }

        let mut self_collision_cost = 0.0f32;
        if let Some(self_cost) = self_collision_term.as_mut() {
            let spheres = kinematics.num_spheres();
            self_output.value.resize(&[1, samples], 0.0)?;
            self_output
                .gradient
                .spheres
                .as_mut()
                .ok_or(TrajOptError::InvalidInput(
                    "the self-collision output has no sphere gradient",
                ))?
                .resize(&[1, samples, spheres, 4], 0.0)?;
            self_cost.forward_into(self_output, fk_state.robot_spheres())?;
            self_collision_cost = self_output.value.data().iter().copied().sum::<f32>();
            if self_collision_cost > 0.0 {
                let points = fk_state.robot_spheres().data();
                let cotangent = self_output
                    .gradient
                    .spheres
                    .as_ref()
                    .ok_or(TrajOptError::InvalidInput(
                        "the self-collision output has no sphere gradient",
                    ))?
                    .data();
                let links = kinematics.model().links().len();
                for sample in 0..samples {
                    link_frames_into(fk_state.link_poses(), links, link_frames, sample)
                        .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
                    let span = sample * spheres * 4..(sample + 1) * spheres * 4;
                    chain_spheres(
                        &mut position[sample * dof..(sample + 1) * dof],
                        &points[span.clone()],
                        &cotangent[span],
                        link_frames,
                        kinematics.model(),
                        sphere_columns,
                    )
                    .map_err(|error| TrajOptError::Kinematics(format!("{error:?}")))?;
                }
            }
        }

        let links = kinematics.tool_frames().len();
        pose.output.value.resize(&[1, samples], 0.0)?;
        pose.output
            .gradient
            .tool_position
            .as_mut()
            .ok_or(TrajOptError::InvalidInput(
                "the tool-pose output has no position gradient",
            ))?
            .resize(&[1, samples, links, 3], 0.0)?;
        pose.output
            .gradient
            .tool_quaternion
            .as_mut()
            .ok_or(TrajOptError::InvalidInput(
                "the tool-pose output has no quaternion gradient",
            ))?
            .resize(&[1, samples, links, 4], 0.0)?;
        pose.position_distance.resize(&[1, samples, links], 0.0)?;
        pose.rotation_distance.resize(&[1, samples, links], 0.0)?;
        pose.goalset_index.resize(samples * links, 0);
        pose_cost.forward_into(pose, fk_state.tool_poses(), goal, &[0], &[samples])?;
        let pose_cost_total = pose.output.value.data().iter().copied().sum::<f32>();
        let position_cotangent = pose
            .output
            .gradient
            .tool_position
            .as_ref()
            .ok_or(TrajOptError::InvalidInput(
                "the tool-pose output has no position gradient",
            ))?
            .data();
        let quaternion_cotangent = pose
            .output
            .gradient
            .tool_quaternion
            .as_ref()
            .ok_or(TrajOptError::InvalidInput(
                "the tool-pose output has no quaternion gradient",
            ))?
            .data();
        let jacobians = fk_state.tool_jacobians().data();
        let quaternions = fk_state.tool_poses().quaternion().data();
        for sample in 0..samples {
            for link in 0..links {
                let index = sample * links + link;
                let quaternion = &quaternions[index * 4..index * 4 + 4];
                let angular = angular_gradient(
                    [
                        quaternion_cotangent[index * 4],
                        quaternion_cotangent[index * 4 + 1],
                        quaternion_cotangent[index * 4 + 2],
                        quaternion_cotangent[index * 4 + 3],
                    ],
                    [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
                );
                let base = index * 6 * dof;
                for joint_index in 0..dof {
                    let mut value = 0.0f32;
                    for axis in 0..3 {
                        value += jacobians[base + axis * dof + joint_index]
                            * position_cotangent[index * 3 + axis];
                        value += jacobians[base + (3 + axis) * dof + joint_index] * angular[axis];
                    }
                    position[sample * dof + joint_index] += value;
                }
            }
        }

        let terminal = samples - 1;
        let position_error = pose
            .position_distance
            .data()
            .iter()
            .skip(terminal * links)
            .take(links)
            .copied()
            .fold(0.0f32, f32::max);
        let rotation_error = pose
            .rotation_distance
            .data()
            .iter()
            .skip(terminal * links)
            .take(links)
            .copied()
            .fold(0.0f32, f32::max);
        let total = cspace_cost + collision_cost + self_collision_cost + pose_cost_total;
        if !total.is_finite()
            || position.iter().any(|value| !value.is_finite())
            || velocity.iter().any(|value| !value.is_finite())
            || acceleration.iter().any(|value| !value.is_finite())
            || jerk.iter().any(|value| !value.is_finite())
        {
            return Err(TrajOptError::InvalidInput(
                "the trajectory objective produced a non-finite value",
            ));
        }
        let plan = InterpolationPlan::new(spline, InterpolationRequest::new(cfg.max_dt))
            .map_err(|error| TrajOptError::Trajectory(format!("{error:?}")))?;
        if plan.samples() != samples {
            return Err(TrajOptError::Trajectory(
                "the dense plan and the objective horizon disagree".to_owned(),
            ));
        }
        accumulate_control_gradient(
            &plan,
            knot_count,
            dof,
            cfg.knot_dt,
            position,
            velocity,
            acceleration,
            jerk,
            control_gradient,
        );
        for row in 1..knot_count - 1 {
            let source = row * dof;
            let target = (row - 1) * dof;
            parameter_gradient[target..target + dof]
                .copy_from_slice(&control_gradient[source..source + dof]);
        }
        Ok(TrajectoryObjectiveValue {
            cost: total,
            cspace_cost,
            collision_cost,
            self_collision_cost,
            pose_cost: pose_cost_total,
            position_error,
            rotation_error,
            feasible: collision_cost <= 0.0 && self_collision_cost <= 0.0 && total.is_finite(),
        })
    }

    fn evaluate_seed(
        &mut self,
        start: &JointState,
        seed: &JointState,
        goal_pose: &Pose,
    ) -> Result<SeedEvaluation, TrajOptError> {
        let seed_values = self.joint_vector(seed, "goal")?;
        let frames = self.kinematics.tool_frames().to_vec();
        let goal_entries = frames
            .into_iter()
            .map(|frame| (frame, goal_pose.clone()))
            .collect::<Vec<_>>();
        let goal = GoalToolPose::from_poses(&goal_entries, 1)?;
        self.evaluate_seed_goal(start, seed, &goal, &seed_values)
    }

    fn evaluate_seed_goal(
        &mut self,
        start: &JointState,
        seed: &JointState,
        goal: &GoalToolPose,
        target: &[f32],
    ) -> Result<SeedEvaluation, TrajOptError> {
        let start_values = self.joint_vector(start, "start")?;
        let seed_values = self.joint_vector(seed, "goal")?;
        let controls = self.linear_controls(&start_values, &seed_values);
        let buffer = self.dense_state_buffer(&controls)?;
        let metrics = self.path_cost(&buffer, Some(goal), Some(target))?;
        let plan = self.plan_for(&controls, self.cfg.max_dt)?;
        let duration =
            (plan.samples().saturating_sub(1)) as f32 * plan.dt().unwrap_or(self.cfg.knot_dt);
        Ok(SeedEvaluation {
            cost: metrics.total,
            pose_cost: metrics.pose_cost,
            cspace_cost: metrics.cspace_cost,
            collision_cost: metrics.collision_cost,
            self_collision_cost: metrics.self_collision_cost,
            position_error: metrics.position_error,
            rotation_error: metrics.rotation_error,
            duration,
        })
    }
}

/// Outcome of one bounded interior-row solve.
struct OptimizedPath {
    /// Cost and per-term breakdown at the final iterate.
    value: TrajectoryObjectiveValue,
    /// Accepted iterations of the returned seed.
    iterations: usize,
    /// The returned seed's optimizer failure text, when it stopped.
    optimizer_error: Option<String>,
    /// Per-seed outcomes when more than one seed ran.
    seeds: Option<Vec<TrajOptSeed>>,
}

/// Write one seed's control polygon.
///
/// Seed `0` is the linear start-to-goal polygon. Seed `s > 0` adds a closed-form
/// parabolic bulge to the interior rows: amplitude `0.25 * ceil(s / 2)` of the
/// start-to-goal delta, positive for odd `s` and negative for even `s`, weighted
/// by `4 t (1 - t)` over the knot row's normalized progress `t`. There is no
/// RNG, so the same request always generates the same polygons; the first and
/// last control rows stay pinned.
fn fill_seed_controls(
    controls: &mut [f32],
    start: &[f32],
    goal: &[f32],
    knot_count: usize,
    dof: usize,
    seed: usize,
) {
    for step in 0..knot_count {
        let alpha = step as f32 / (knot_count - 1) as f32;
        for joint in 0..dof {
            controls[step * dof + joint] = start[joint] + alpha * (goal[joint] - start[joint]);
        }
    }
    if seed == 0 {
        return;
    }
    let sign = if seed % 2 == 1 { 1.0f32 } else { -1.0 };
    let amplitude = 0.25 * (seed.div_ceil(2) as f32);
    for row in 1..knot_count - 1 {
        let progress = row as f32 / (knot_count - 1) as f32;
        let bump = 4.0 * progress * (1.0 - progress);
        for joint in 0..dof {
            controls[row * dof + joint] += sign * amplitude * bump * (goal[joint] - start[joint]);
        }
    }
}

/// Whether a seed beats the current best.
///
/// Feasibility ranks first, then a seed that produced a usable iterate outranks
/// one whose optimizer errored, and only then the cost decides. A multi-seed
/// solve must never report `OptimizerExhausted` while a feasible, error-free
/// seed exists.
fn seed_is_better(
    cost: f32,
    feasible: bool,
    error: Option<&str>,
    best_cost: f32,
    best_feasible: bool,
    best_error: Option<&str>,
) -> bool {
    let rank = (feasible, error.is_none());
    let best_rank = (best_feasible, best_error.is_none());
    rank > best_rank || (rank == best_rank && cost < best_cost)
}

/// Whether every category of `requested` fits inside `allowed`.
fn capacity_fits(requested: SceneCapacity, allowed: SceneCapacity) -> bool {
    requested.cuboid <= allowed.cuboid
        && requested.mesh <= allowed.mesh
        && requested.capsule <= allowed.capsule
        && requested.cylinder <= allowed.cylinder
        && requested.sphere <= allowed.sphere
        && requested.voxel_grid <= allowed.voxel_grid
        && requested.voxels_per_grid <= allowed.voxels_per_grid
}

fn link_frame_scratch(kinematics: &Kinematics) -> Vec<Frame> {
    let frame = Frame {
        rotation: Mat3::IDENTITY,
        translation: Vec3::ZERO,
    };
    vec![frame; kinematics.model().links().len()]
}

struct PathMetrics {
    total: f32,
    cspace_cost: f32,
    collision_cost: f32,
    self_collision_cost: f32,
    pose_cost: f32,
    position_error: f32,
    rotation_error: f32,
    /// Whether the path is collision free and the cost finite.
    #[allow(dead_code)]
    feasible: bool,
}

#[cfg(test)]
mod seed_rank_tests {
    use super::seed_is_better;

    #[test]
    fn error_seed_never_beats_a_feasible_error_free_seed() {
        // Seed 0 errored after a cheaper iterate; seed 1 is feasible and
        // error-free. The ranking must prefer seed 1 so a multi-seed solve
        // cannot report OptimizerExhausted while a feasible path exists.
        assert!(seed_is_better(
            0.5,
            true,
            None,
            1.0,
            true,
            Some("numerical")
        ));
        assert!(!seed_is_better(
            0.5,
            true,
            Some("numerical"),
            1.0,
            true,
            None
        ));
        // Feasibility still outranks the error flag when the seeds disagree.
        assert!(seed_is_better(
            2.0,
            true,
            Some("numerical"),
            1.0,
            false,
            None
        ));
        // Equal rank falls back to cost.
        assert!(seed_is_better(0.9, true, None, 1.0, true, None));
    }
}
