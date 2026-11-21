// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed-path time optimization with velocity, acceleration, torque, and jerk limits.
//!
//! The path is a cubic action polygon `[B, K, D]`. Its last action is replaced by
//! the goal, and four start supports come from the start state exactly as
//! `sample_joint` in
//! `curobo/_src/curobolib/kernels/trajectory/timeopt/timeopt_path_helpers.cuh`
//! builds them. A clamped cubic squared-speed profile `x(s) = sum N_k(s) y_k >= 0`
//! with [`crate::timing::SPEED_CONTROLS`] coefficients turns the normalized path
//! derivatives `P', P'', P'''` into physical motion:
//!
//! ```text
//! qd  = P' sqrt(x)
//! qdd = P'' x + 0.5 P' x'
//! qjt = sqrt(x) (P''' x + 1.5 P'' x' + 0.5 P' x'')
//! ```
//!
//! Rigid-body torque is affine in `x` and `x'` at a fixed configuration:
//!
//! ```text
//! tau = g(q) + 0.5 A(q) x' + B(q) x,   A = M(q) P',   B = M(q) P'' + C(q, P') P'
//! ```
//!
//! so RNEA at `(q, P', 0)` and `(q, 0, P'')` from [`curobo_kinematics::Dynamics`]
//! yields the three coefficients of every sample exactly. An effort bound is
//! therefore a hard linear row on the timing controls, not a sampled guess.
//!
//! The CPU reference minimizes the mean inverse square root of the profile — the
//! duration up to one quadrature — with a primal-dual interior-point method on
//! the [`TimeOptTables`] grid. Every row is linear in `y`: velocity, signed
//! acceleration, signed effort, positivity, and the jerk row
//! `|sqrt(x) v(y)| <= jlim` with `sqrt(x)` frozen at the seed, which is the same
//! linearization the CUDA path uses. The program is strictly convex and has one
//! optimum, so two implementations agree whatever path their iterations take.
//!
//! Freezing the jerk factor leaves the true jerk loose in the direction where
//! the profile speeds up. The finished profile is therefore validated at every
//! grid point against all four families with the exact affine torque model and
//! slowed by one global scale. That scale restores feasibility exactly: velocity
//! grows with its square root, acceleration, effort, and squared speed with the
//! scale itself, and jerk with its three-halves power. The only bound a slowed
//! path cannot meet is an effort limit that gravity alone exceeds; that returns
//! [`TrajectoryError::TorqueInfeasible`].

use curobo_kinematics::Dynamics;
use curobo_types::{JointState, Tensor, TypeError};

use crate::basis::{CUBIC_SUPPORT, cubic_basis};
use crate::boundary::{BoundaryState, start_support};
use crate::error::TrajectoryError;
use crate::layout::MAX_SPLINE_KNOTS;
use crate::timeopt_tables::{MIN_TIMEOPT_KNOTS, QUADRATURE_NODES, TimeOptTables};
use crate::timing::{SPEED_CONTROLS, SPEED_SPANS};

/// Production uniform duration/constraint intervals of the exported tables.
pub const DEFAULT_TIMEOPT_INTERVALS: usize = 511;

/// Default predictor-corrector iteration budget of the CPU reference.
pub const DEFAULT_TIMEOPT_ITERATIONS: usize = 30;

/// Floor applied to a squared speed before a reciprocal square root.
const SPEED_FLOOR: f32 = 1.0e-20;

/// Step damping that keeps a fraction-to-boundary step strictly inside the cone.
const STEP_FRACTION: f32 = 0.995;

/// Seed margin that keeps the interior-point start strictly feasible.
const SEED_MARGIN: f32 = 1.0e-4;

/// Fixed-shape configuration of one fixed-path time optimization.
///
/// The defaults mirror `TrajectoryTimeOptCfg`, except that
/// [`TimeOptConfig::new`] budgets enough iterations for the CPU reference to
/// converge instead of the ten fixed CUDA graph iterations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeOptConfig {
    /// Action knots `K` per lane, including the replaced final action.
    pub n_knots: usize,
    /// Independent paths `B` optimized together.
    pub num_lanes: usize,
    /// Path coordinates `D`.
    pub dof: usize,
    /// Uniform duration/constraint intervals `G`.
    pub num_intervals: usize,
    /// Predictor-corrector iterations of one relinearizing solve.
    pub max_iterations: usize,
    /// Whether the request supplies a reference knot interval.
    pub reference: bool,
    /// Scale applied to velocity, acceleration, and effort limits.
    pub limit_scale: f32,
    /// Scale applied to the jerk limit only.
    pub jerk_limit_scale: f32,
    /// Complementarity gap that ends an interior-point solve.
    pub gap_tolerance: f32,
    /// Relative tolerance of the final sampled limit check.
    pub feasibility_tolerance: f32,
}

impl TimeOptConfig {
    /// Build the production configuration of one layout.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidControlCount`] unless `2 <= n_knots <=
    /// 1024` and [`TrajectoryError::InvalidValue`] for an empty lane batch, a DoF
    /// outside `1..=64`, or a non-positive iteration or interval count.
    pub fn new(n_knots: usize, num_lanes: usize, dof: usize) -> Result<Self, TrajectoryError> {
        Self {
            n_knots,
            num_lanes,
            dof,
            num_intervals: DEFAULT_TIMEOPT_INTERVALS,
            max_iterations: DEFAULT_TIMEOPT_ITERATIONS,
            reference: false,
            limit_scale: 0.95,
            jerk_limit_scale: 0.95,
            gap_tolerance: 1.0e-7,
            feasibility_tolerance: 2.0e-5,
        }
        .validated()
    }

    /// The same configuration with a reference-timing request layout.
    ///
    /// # Errors
    ///
    /// Returns the [`TimeOptConfig::new`] errors.
    pub fn with_reference(mut self, reference: bool) -> Result<Self, TrajectoryError> {
        self.reference = reference;
        self.validated()
    }

    /// Require a layout this crate can optimize.
    ///
    /// # Errors
    ///
    /// Returns the validation errors documented on [`TimeOptConfig::new`].
    fn validated(self) -> Result<Self, TrajectoryError> {
        if !(MIN_TIMEOPT_KNOTS..=MAX_SPLINE_KNOTS).contains(&self.n_knots) {
            return Err(TrajectoryError::InvalidControlCount {
                min: MIN_TIMEOPT_KNOTS,
                max: MAX_SPLINE_KNOTS,
                count: self.n_knots,
            });
        }
        if self.num_lanes == 0 || self.dof == 0 || self.dof > 64 {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.lanes",
                detail: format!(
                    "needs at least one lane and 1 to 64 joints, got {} lanes of {} joints",
                    self.num_lanes, self.dof
                ),
            });
        }
        for (what, value) in [
            ("time_opt.num_intervals", self.num_intervals),
            ("time_opt.max_iterations", self.max_iterations),
        ] {
            if value < 1 {
                return Err(TrajectoryError::InvalidValue {
                    what,
                    detail: "must be at least one".to_owned(),
                });
            }
        }
        if self.num_intervals > crate::timeopt_tables::MAX_TIMEOPT_INTERVALS {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.num_intervals",
                detail: format!(
                    "must not exceed {}",
                    crate::timeopt_tables::MAX_TIMEOPT_INTERVALS
                ),
            });
        }
        for (what, value) in [
            ("time_opt.limit_scale", self.limit_scale),
            ("time_opt.jerk_limit_scale", self.jerk_limit_scale),
            ("time_opt.gap_tolerance", self.gap_tolerance),
            ("time_opt.feasibility_tolerance", self.feasibility_tolerance),
        ] {
            if !value.is_finite() || value <= 0.0 || value > 1.0 {
                return Err(TrajectoryError::InvalidValue {
                    what,
                    detail: "must be finite and in (0, 1]".to_owned(),
                });
            }
        }
        Ok(self)
    }
}

/// Per-joint limits of one fixed-path time optimization.
///
/// Velocity, acceleration, and jerk limits are magnitudes; effort bounds are
/// signed, matching `joint_limits.effort` in the Python configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeOptLimits {
    velocity: Vec<f32>,
    acceleration: Vec<f32>,
    jerk: Vec<f32>,
    effort_lower: Vec<f32>,
    effort_upper: Vec<f32>,
}

impl TimeOptLimits {
    /// Build limits from one magnitude or signed bound per joint.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] for mismatched or empty
    /// vectors, non-finite values, non-positive magnitude limits, or an effort
    /// interval whose lower bound exceeds its upper bound.
    pub fn new(
        velocity: &[f32],
        acceleration: &[f32],
        jerk: &[f32],
        effort_lower: &[f32],
        effort_upper: &[f32],
    ) -> Result<Self, TrajectoryError> {
        let dof = velocity.len();
        if dof == 0
            || acceleration.len() != dof
            || jerk.len() != dof
            || effort_lower.len() != dof
            || effort_upper.len() != dof
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.limits",
                detail: format!(
                    "expected one value per joint, found {}/{}/{}/{}/{}",
                    velocity.len(),
                    acceleration.len(),
                    jerk.len(),
                    effort_lower.len(),
                    effort_upper.len()
                ),
            });
        }
        for (what, values) in [
            ("time_opt.velocity", velocity),
            ("time_opt.acceleration", acceleration),
            ("time_opt.jerk", jerk),
        ] {
            if values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            {
                return Err(TrajectoryError::InvalidValue {
                    what,
                    detail: "magnitude limits must be finite and positive".to_owned(),
                });
            }
        }
        if effort_lower
            .iter()
            .zip(effort_upper.iter())
            .any(|(lower, upper)| !lower.is_finite() || !upper.is_finite() || lower > upper)
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.effort",
                detail: "effort bounds must be finite and ordered".to_owned(),
            });
        }
        Ok(Self {
            velocity: velocity.to_vec(),
            acceleration: acceleration.to_vec(),
            jerk: jerk.to_vec(),
            effort_lower: effort_lower.to_vec(),
            effort_upper: effort_upper.to_vec(),
        })
    }

    /// Velocity magnitude per joint.
    #[must_use]
    pub fn velocity(&self) -> &[f32] {
        &self.velocity
    }

    /// Acceleration magnitude per joint.
    #[must_use]
    pub fn acceleration(&self) -> &[f32] {
        &self.acceleration
    }

    /// Jerk magnitude per joint.
    #[must_use]
    pub fn jerk(&self) -> &[f32] {
        &self.jerk
    }

    /// Lower effort bound per joint.
    #[must_use]
    pub fn effort_lower(&self) -> &[f32] {
        &self.effort_lower
    }

    /// Upper effort bound per joint.
    #[must_use]
    pub fn effort_upper(&self) -> &[f32] {
        &self.effort_upper
    }
}

/// One retiming request on a fixed path.
#[derive(Clone, Copy, Debug)]
pub struct TimeOptRequest<'a> {
    /// Action controls `[B, K, D]`; every lane's final action is replaced by its goal.
    pub controls: &'a Tensor,
    /// Start positions `[B * D]`.
    pub start: &'a [f32],
    /// Goal positions `[B * D]`.
    pub goal: &'a [f32],
    /// Start position and derivatives `[B * D]`, required by reference timing.
    ///
    /// Without a reference interval the start must be at rest and this field is
    /// ignored.
    pub start_state: Option<&'a [BoundaryState]>,
    /// Reference knot interval `[B]`, which enables reference timing.
    pub knot_dt: Option<&'a [f32]>,
    /// Rigid-body model that supplies the three torque coefficients.
    pub dynamics: &'a Dynamics,
}

/// Optimized timing, time table, and sampled states of every lane.
#[derive(Clone, Debug)]
pub struct TimeOptOutput {
    timing: Tensor,
    time: Tensor,
    dt: Tensor,
    position: Tensor,
    velocity: Tensor,
    acceleration: Tensor,
    jerk: Tensor,
    torque: Tensor,
    duration: Vec<f32>,
}

impl TimeOptOutput {
    /// Physical squared-speed controls `[B, 32]` of the returned time law.
    #[must_use]
    pub fn timing(&self) -> &Tensor {
        &self.timing
    }

    /// Nondecreasing time table `[B, G + 1]`, starting at zero.
    #[must_use]
    pub fn time(&self) -> &Tensor {
        &self.time
    }

    /// Duration of every uniform interval `[B, G]`.
    #[must_use]
    pub fn dt(&self) -> &Tensor {
        &self.dt
    }

    /// Positions `[B, G + 1, D]` on the uniform output grid.
    #[must_use]
    pub fn position(&self) -> &Tensor {
        &self.position
    }

    /// Velocities `[B, G + 1, D]`.
    #[must_use]
    pub fn velocity(&self) -> &Tensor {
        &self.velocity
    }

    /// Accelerations `[B, G + 1, D]`.
    #[must_use]
    pub fn acceleration(&self) -> &Tensor {
        &self.acceleration
    }

    /// Jerks `[B, G + 1, D]`.
    #[must_use]
    pub fn jerk(&self) -> &Tensor {
        &self.jerk
    }

    /// RNEA torques `[B, G + 1, D]` of the returned states.
    #[must_use]
    pub fn torque(&self) -> &Tensor {
        &self.torque
    }

    /// Duration of every lane in seconds.
    ///
    /// Every lane satisfies its limits when [`TimeOptSolver::retime`] returns
    /// `Ok`; an infeasible lane is a typed error instead.
    #[must_use]
    pub fn duration(&self) -> &[f32] {
        &self.duration
    }
}

/// One linearized constraint row on the 32 timing controls.
#[derive(Clone, Copy, Debug)]
struct Row {
    first: usize,
    coeff: [f32; CUBIC_SUPPORT],
    bound: f32,
}

impl Row {
    fn value(&self, controls: &[f32]) -> f32 {
        let mut sum = 0.0;
        for (slot, coefficient) in self.coeff.iter().enumerate() {
            sum += coefficient * controls[self.first + slot];
        }
        sum
    }

    fn directional(&self, direction: &[f32]) -> f32 {
        let mut sum = 0.0;
        for (slot, coefficient) in self.coeff.iter().enumerate() {
            sum += coefficient * direction[self.first + slot];
        }
        sum
    }
}

/// Working set of one primal-dual interior-point solve.
struct InteriorPoint {
    controls: [f32; SPEED_CONTROLS],
    slack: Vec<f32>,
    dual: Vec<f32>,
    hessian: Vec<f32>,
    gradient: [f32; SPEED_CONTROLS],
    factor: Vec<f32>,
    scale: [f32; SPEED_CONTROLS],
    step_controls: [f32; SPEED_CONTROLS],
    step_slack: Vec<f32>,
    step_dual: Vec<f32>,
    target: Vec<f32>,
    rhs: [f32; SPEED_CONTROLS],
    scaled: [f32; SPEED_CONTROLS],
    solution: [f32; SPEED_CONTROLS],
}

impl InteriorPoint {
    fn new(capacity: usize) -> Self {
        Self {
            controls: [1.0; SPEED_CONTROLS],
            slack: vec![1.0; capacity],
            dual: vec![1.0e-4; capacity],
            hessian: vec![0.0; SPEED_CONTROLS * SPEED_CONTROLS],
            gradient: [0.0; SPEED_CONTROLS],
            factor: vec![0.0; SPEED_CONTROLS * SPEED_CONTROLS],
            scale: [1.0; SPEED_CONTROLS],
            step_controls: [0.0; SPEED_CONTROLS],
            step_slack: vec![0.0; capacity],
            step_dual: vec![0.0; capacity],
            target: vec![0.0; capacity],
            rhs: [0.0; SPEED_CONTROLS],
            scaled: [0.0; SPEED_CONTROLS],
            solution: [0.0; SPEED_CONTROLS],
        }
    }
}

/// Per-lane sampled path and torque coefficients.
struct LaneProblem {
    path: Vec<f32>,
    gravity: Vec<f32>,
    torque_slope: Vec<f32>,
    torque_speed: Vec<f32>,
    jerk_root: Vec<f32>,
    boundary: Vec<f32>,
    rows: Vec<Row>,
    stationary: Vec<bool>,
}

impl LaneProblem {
    fn new(points: usize, dof: usize) -> Self {
        Self {
            path: vec![0.0; 4 * points * dof],
            gravity: vec![0.0; points * dof],
            torque_slope: vec![0.0; points * dof],
            torque_speed: vec![0.0; points * dof],
            jerk_root: vec![0.0; points],
            boundary: vec![0.0; 4 * dof],
            rows: Vec::with_capacity(points * dof * 7 + SPEED_CONTROLS),
            stationary: vec![false; points],
        }
    }
}

/// Seed profile scale and fixed-control count of one lane.
#[derive(Clone, Copy, Debug)]
struct Seed {
    base: f32,
    fixed: usize,
}

/// Result of one optimized lane before it is copied into the output tensors.
#[derive(Clone, Debug)]
struct LaneOutput {
    timing: [f32; SPEED_CONTROLS],
    time: Vec<f32>,
    dt: Vec<f32>,
    position: Vec<f32>,
    velocity: Vec<f32>,
    acceleration: Vec<f32>,
    jerk: Vec<f32>,
    torque: Vec<f32>,
    duration: f32,
}

/// Fixed-path time optimizer for one configuration and limit set.
///
/// Construction builds the [`TimeOptTables`] once. Requests reuse that grid and
/// only resample their own path, so a planner keeps one instance per layout.
#[derive(Debug)]
pub struct TimeOptSolver {
    config: TimeOptConfig,
    limits: TimeOptLimits,
    tables: TimeOptTables,
}

impl TimeOptSolver {
    /// Build the fixed tables of one configuration.
    ///
    /// The configured scales are applied here, so every limit this optimizer
    /// enforces is the requested bound times `limit_scale`, or the jerk bound
    /// times `jerk_limit_scale`, matching `TrajectoryTimeOptCfg`.
    ///
    /// # Errors
    ///
    /// Returns the [`TimeOptConfig`] validation errors,
    /// [`TrajectoryError::InvalidValue`] when the limits do not have one value
    /// per joint, and the [`TimeOptTables::new`] errors.
    pub fn new(config: TimeOptConfig, limits: TimeOptLimits) -> Result<Self, TrajectoryError> {
        let config = config.validated()?;
        if limits.velocity.len() != config.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.limits",
                detail: format!(
                    "expected one limit per joint, found {} for {} joints",
                    limits.velocity.len(),
                    config.dof
                ),
            });
        }
        let scale = config.limit_scale;
        let limits = TimeOptLimits {
            velocity: limits.velocity.iter().map(|value| value * scale).collect(),
            acceleration: limits
                .acceleration
                .iter()
                .map(|value| value * scale)
                .collect(),
            jerk: limits
                .jerk
                .iter()
                .map(|value| value * config.jerk_limit_scale)
                .collect(),
            effort_lower: limits
                .effort_lower
                .iter()
                .map(|value| value.max(value * scale))
                .collect(),
            effort_upper: limits
                .effort_upper
                .iter()
                .map(|value| value.min(value * scale))
                .collect(),
        };
        let tables = TimeOptTables::new(
            config.n_knots,
            config.dof,
            config.num_intervals,
            config.reference,
        )?;
        Ok(Self {
            config,
            limits,
            tables,
        })
    }

    /// Layout this optimizer was constructed for.
    #[must_use]
    pub const fn config(&self) -> &TimeOptConfig {
        &self.config
    }

    /// Limits this optimizer enforces, including the configured scales.
    #[must_use]
    pub const fn limits(&self) -> &TimeOptLimits {
        &self.limits
    }

    /// Static tables shared by every request of this layout.
    #[must_use]
    pub const fn tables(&self) -> &TimeOptTables {
        &self.tables
    }

    /// Retime every lane of a fixed path under the configured limits.
    ///
    /// The returned trajectory is feasible by construction: after the
    /// optimization the profile is checked at every grid point against velocity,
    /// acceleration, jerk, and the RNEA effort bounds, and a single global
    /// slowdown removes any residual violation. A path whose gravity torque
    /// already exceeds an effort bound returns
    /// [`TrajectoryError::TorqueInfeasible`]; a stationary path returns the
    /// documented zero duration with rest states and gravity torque.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::Type`] for mis-shaped controls, start, or goal
    /// tensors, [`TrajectoryError::InvalidValue`] for a mismatched reference
    /// timing contract or non-finite inputs, [`TrajectoryError::TorqueInfeasible`]
    /// for an unreachable effort bound, [`TrajectoryError::Infeasible`] when
    /// another family cannot be satisfied, and [`TrajectoryError::Dynamics`] when
    /// the rigid-body model rejects a sample.
    pub fn retime(&self, request: &TimeOptRequest<'_>) -> Result<TimeOptOutput, TrajectoryError> {
        self.validate_request(request)?;
        let lanes = self.config.num_lanes;
        let dof = self.config.dof;
        let nodes = self.config.num_intervals + 1;
        let intervals = self.config.num_intervals;
        let mut output = TimeOptOutput {
            timing: Tensor::zeros(&[lanes, SPEED_CONTROLS]).map_err(TrajectoryError::shape)?,
            time: Tensor::zeros(&[lanes, nodes]).map_err(TrajectoryError::shape)?,
            dt: Tensor::zeros(&[lanes, intervals]).map_err(TrajectoryError::shape)?,
            position: Tensor::zeros(&[lanes, nodes, dof]).map_err(TrajectoryError::shape)?,
            velocity: Tensor::zeros(&[lanes, nodes, dof]).map_err(TrajectoryError::shape)?,
            acceleration: Tensor::zeros(&[lanes, nodes, dof]).map_err(TrajectoryError::shape)?,
            jerk: Tensor::zeros(&[lanes, nodes, dof]).map_err(TrajectoryError::shape)?,
            torque: Tensor::zeros(&[lanes, nodes, dof]).map_err(TrajectoryError::shape)?,
            duration: vec![0.0; lanes],
        };
        for lane in 0..lanes {
            let lane_result = self.retime_lane(lane, request)?;
            output.timing.data_mut()[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS]
                .copy_from_slice(&lane_result.timing);
            output.time.data_mut()[lane * nodes..(lane + 1) * nodes]
                .copy_from_slice(&lane_result.time);
            output.dt.data_mut()[lane * intervals..(lane + 1) * intervals]
                .copy_from_slice(&lane_result.dt);
            for (target, source) in [
                (&mut output.position, &lane_result.position),
                (&mut output.velocity, &lane_result.velocity),
                (&mut output.acceleration, &lane_result.acceleration),
                (&mut output.jerk, &lane_result.jerk),
                (&mut output.torque, &lane_result.torque),
            ] {
                target.data_mut()[lane * nodes * dof..(lane + 1) * nodes * dof]
                    .copy_from_slice(source);
            }
            output.duration[lane] = lane_result.duration;
        }
        Ok(output)
    }

    /// Require a request this optimizer can evaluate.
    ///
    /// # Errors
    ///
    /// Returns the errors documented on [`TimeOptSolver::retime`].
    fn validate_request(&self, request: &TimeOptRequest<'_>) -> Result<(), TrajectoryError> {
        if request.controls.rank() != 3 {
            return Err(TrajectoryError::shape(curobo_types::ShapeError::Rank {
                what: "time_opt.controls",
                expected: 3,
                got: request.controls.shape().to_vec(),
            }));
        }
        let shape = request.controls.shape();
        if shape[0] != self.config.num_lanes
            || shape[1] != self.config.n_knots
            || shape[2] != self.config.dof
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.controls",
                detail: format!(
                    "expected [{}, {}, {}], got {shape:?}",
                    self.config.num_lanes, self.config.n_knots, self.config.dof
                ),
            });
        }
        let boundary = self.config.num_lanes * self.config.dof;
        if request.start.len() != boundary || request.goal.len() != boundary {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.boundary",
                detail: format!(
                    "expected {boundary} start and goal values, found {} and {}",
                    request.start.len(),
                    request.goal.len()
                ),
            });
        }
        if request
            .start_state
            .is_some_and(|state| state.len() != boundary)
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.start_state",
                detail: format!("expected {boundary} start states"),
            });
        }
        if self.config.reference != request.knot_dt.is_some() {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.knot_dt",
                detail: "the request must supply a reference interval exactly when the configuration enables reference timing"
                    .to_owned(),
            });
        }
        if let Some(dt) = request.knot_dt
            && (dt.len() != self.config.num_lanes
                || dt.iter().any(|value| !value.is_finite() || *value <= 0.0))
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.knot_dt",
                detail: "reference intervals must be finite, positive, and match the lane batch"
                    .to_owned(),
            });
        }
        if request.dynamics.dof() != self.config.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.dynamics",
                detail: format!(
                    "expected a {} joint model, got {}",
                    self.config.dof,
                    request.dynamics.dof()
                ),
            });
        }
        if !request.controls.is_finite()
            || request.start.iter().any(|value| !value.is_finite())
            || request.goal.iter().any(|value| !value.is_finite())
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.input",
                detail: "controls, start, and goal must be finite".to_owned(),
            });
        }
        Ok(())
    }

    /// Sample one lane's path, optimize its timing, and validate the result.
    fn retime_lane(
        &self,
        lane: usize,
        request: &TimeOptRequest<'_>,
    ) -> Result<LaneOutput, TrajectoryError> {
        let dof = self.config.dof;
        let points = self.tables.points();
        let intervals = self.config.num_intervals;
        let nodes = intervals + 1;
        let mut lane_problem = LaneProblem::new(points, dof);
        self.sample_lane(lane, request, &mut lane_problem)?;
        self.mark_stationary_nodes(&mut lane_problem);
        let start = &request.start[lane * dof..(lane + 1) * dof];
        let goal = &request.goal[lane * dof..(lane + 1) * dof];
        let stationary = self.is_stationary(lane, request, &lane_problem, start, goal);
        self.torque_coefficients(request.dynamics, &mut lane_problem)?;
        if stationary {
            return self.stationary_output(request.dynamics, &lane_problem, start);
        }
        let seed = self.seed_bounds(lane, request, &lane_problem)?;
        let mut interior = InteriorPoint::new(points * dof * 7 + SPEED_CONTROLS);
        self.seed_jerk_roots(&mut lane_problem, seed.base);
        self.build_rows(&mut lane_problem, seed.base, seed.fixed);
        let count = lane_problem.rows.len();
        interior.slack.resize(count, 1.0);
        interior.dual.resize(count, 1.0e-4);
        interior.target.resize(count, 0.0);
        interior.step_slack.resize(count, 0.0);
        interior.step_dual.resize(count, 0.0);
        for (index, row) in lane_problem.rows.iter().enumerate() {
            interior.slack[index] = (row.bound - row.value(&interior.controls)).max(1.0e-4);
            interior.dual[index] = 1.0e-4;
        }
        self.interior_point(
            &lane_problem.rows,
            &lane_problem.stationary,
            &mut interior,
            seed.fixed,
            lane,
        )?;
        let mut timing = [0.0f32; SPEED_CONTROLS];
        for (target, control) in timing.iter_mut().zip(interior.controls.iter()) {
            *target = control * seed.base;
        }
        for _ in 0..2 {
            let scale = self.feasible_scale(lane, &lane_problem, &timing)?;
            if scale >= 1.0 {
                break;
            }
            for value in &mut timing {
                *value *= scale;
            }
        }
        self.finish_lane(lane, request, &lane_problem, &timing, intervals, nodes)
    }

    /// Sample one lane's normalized path and its three derivatives.
    fn sample_lane(
        &self,
        lane: usize,
        request: &TimeOptRequest<'_>,
        lane_problem: &mut LaneProblem,
    ) -> Result<(), TrajectoryError> {
        let dof = self.config.dof;
        let knots = self.config.n_knots;
        let points = self.tables.points();
        let start_offset = usize::from(!self.config.reference);
        let spans = self.tables.spans() as f32;
        for joint in 0..dof {
            let state = match request.start_state {
                Some(states) => states[lane * dof + joint],
                None => BoundaryState {
                    position: request.start[lane * dof + joint],
                    ..BoundaryState::default()
                },
            };
            let knot_dt = request.knot_dt.map_or(0.0, |dt| dt[lane]);
            let support = start_support(state, knot_dt);
            for (slot, value) in support.iter().enumerate() {
                lane_problem.boundary[slot * dof + joint] = *value;
            }
        }
        let controls = request.controls.data();
        let plane = points * dof;
        for point in 0..points {
            let segment = self.tables.segments()[point];
            let basis = cubic_basis(self.tables.local()[point]);
            for joint in 0..dof {
                let mut support = [0.0f32; CUBIC_SUPPORT];
                for (slot, entry) in support.iter_mut().enumerate() {
                    let control = segment + start_offset + slot;
                    *entry = if control < 4 {
                        lane_problem.boundary[control * dof + joint]
                    } else if control >= knots + 3 {
                        request.goal[lane * dof + joint]
                    } else {
                        controls[(lane * knots + control - 4) * dof + joint]
                    };
                }
                let anchor = support[0];
                let mut centered = support;
                for value in &mut centered {
                    *value -= anchor;
                }
                lane_problem.path[point * dof + joint] = dot(&basis.position, &support);
                lane_problem.path[plane + point * dof + joint] =
                    dot(&basis.velocity, &centered) * spans;
                lane_problem.path[2 * plane + point * dof + joint] =
                    dot(&basis.acceleration, &centered) * spans * spans;
                lane_problem.path[3 * plane + point * dof + joint] =
                    dot(&basis.jerk, &centered) * spans * spans * spans;
            }
        }
        if lane_problem.path.iter().any(|value| !value.is_finite()) {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.path",
                detail: format!("lane {lane} samples a non-finite path"),
            });
        }
        Ok(())
    }

    /// Whether every control and start support repeats the start and the goal.
    fn is_stationary(
        &self,
        lane: usize,
        request: &TimeOptRequest<'_>,
        lane_problem: &LaneProblem,
        start: &[f32],
        goal: &[f32],
    ) -> bool {
        let dof = self.config.dof;
        let knots = self.config.n_knots;
        let controls = request.controls.data();
        let mut stationary = true;
        for joint in 0..dof {
            stationary &= start[joint] == goal[joint];
            for slot in 0..4 {
                stationary &= lane_problem.boundary[slot * dof + joint] == start[joint];
            }
            for control in 0..knots {
                stationary &= controls[(lane * knots + control) * dof + joint] == start[joint];
            }
        }
        stationary
    }

    /// Fill the gravity, `x'`, and `x` torque coefficients of every sample.
    ///
    /// The three RNEA stations are gravity `(q, 0, 0)`, the `x'` coefficient
    /// `A = M P'` at `(q, 0, P')`, and the `x` coefficient
    /// `B = M P'' + C P'` at `(q, P', P'')`, the planes the CUDA path packs
    /// before `prepare_coefficients`.
    fn torque_coefficients(
        &self,
        dynamics: &Dynamics,
        lane_problem: &mut LaneProblem,
    ) -> Result<(), TrajectoryError> {
        let plane = self.tables.points() * self.config.dof;
        let position = lane_problem.path[..plane].to_vec();
        let velocity = lane_problem.path[plane..2 * plane].to_vec();
        let acceleration = lane_problem.path[2 * plane..3 * plane].to_vec();
        let zeros = vec![0.0f32; plane];
        let gravity = self.inverse_dynamics(dynamics, &position, &zeros, &zeros)?;
        let immediate = self.inverse_dynamics(dynamics, &position, &zeros, &velocity)?;
        let moving = self.inverse_dynamics(dynamics, &position, &velocity, &acceleration)?;
        for index in 0..plane {
            lane_problem.torque_slope[index] = immediate[index] - gravity[index];
            lane_problem.torque_speed[index] = moving[index] - gravity[index];
        }
        lane_problem.gravity = gravity;
        Ok(())
    }

    /// Evaluate RNEA at `[points, D]` joint states.
    fn inverse_dynamics(
        &self,
        dynamics: &Dynamics,
        position: &[f32],
        velocity: &[f32],
        acceleration: &[f32],
    ) -> Result<Vec<f32>, TrajectoryError> {
        let dof = self.config.dof;
        let points = position.len() / dof;
        let shape = [1, points, dof];
        let tensor = |values: &[f32]| -> Result<Tensor, TypeError> {
            Tensor::new(&shape, values.to_vec()).map_err(TypeError::Shape)
        };
        let state = JointState::new(
            tensor(position)?,
            Some(tensor(velocity)?),
            Some(tensor(acceleration)?),
            None,
            None,
            None,
        )?;
        Ok(dynamics.inverse_dynamics(&state)?.data().to_vec())
    }

    /// Intersect every sample's admissible squared-speed range into one seed.
    ///
    /// The seed profile is one, so it has no slope or curvature: velocity,
    /// acceleration, and jerk then reduce to `x` times the path derivatives, and
    /// torque to gravity plus `B x`. That makes the intersected range exact for
    /// the seed, and the margin keeps every row strictly inside the barrier.
    fn seed_bounds(
        &self,
        lane: usize,
        request: &TimeOptRequest<'_>,
        lane_problem: &LaneProblem,
    ) -> Result<Seed, TrajectoryError> {
        let dof = self.config.dof;
        let points = self.tables.points();
        let mut kinematic_high = f32::INFINITY;
        let mut torque_high = f32::INFINITY;
        let mut torque_low = 0.0f32;
        let mut torque_valid = true;
        for point in 0..points {
            for joint in 0..dof {
                let index = point * dof + joint;
                let velocity = lane_problem.path[points * dof + index].abs();
                let acceleration = lane_problem.path[2 * points * dof + index].abs();
                let jerk = lane_problem.path[3 * points * dof + index].abs();
                if velocity > 0.0 {
                    let ratio = self.limits.velocity[joint] / velocity;
                    kinematic_high = kinematic_high.min(ratio * ratio);
                }
                if acceleration > 0.0 {
                    kinematic_high =
                        kinematic_high.min(self.limits.acceleration[joint] / acceleration);
                }
                if jerk > 0.0 {
                    kinematic_high =
                        kinematic_high.min((self.limits.jerk[joint] / jerk).powf(2.0 / 3.0));
                }
                let slope = lane_problem.torque_speed[index];
                let gravity = lane_problem.gravity[index];
                let lower = self.limits.effort_lower[joint];
                let upper = self.limits.effort_upper[joint];
                if slope != 0.0 {
                    let left = (lower - gravity) / slope;
                    let right = (upper - gravity) / slope;
                    torque_low = torque_low.max(left.min(right));
                    torque_high = torque_high.min(left.max(right));
                    torque_valid &= left.is_finite() && right.is_finite();
                } else {
                    torque_valid &= gravity >= lower && gravity <= upper;
                }
            }
        }
        if !torque_valid {
            return Err(self.torque_failure(lane, lane_problem));
        }
        let high = kinematic_high.min(torque_high);
        let low = torque_low;
        if high <= 0.0 || high < low {
            if torque_high < kinematic_high {
                return Err(self.torque_failure(lane, lane_problem));
            }
            return Err(TrajectoryError::Infeasible {
                lane,
                what: "kinematic",
            });
        }
        let high = if high.is_finite() { high } else { 1.0 };
        let margin = SEED_MARGIN * (high - low);
        let static_start = request.start_state.is_none_or(|states| {
            (0..dof).all(|joint| {
                let state = states[lane * dof + joint];
                state.velocity == 0.0 && state.acceleration == 0.0 && state.jerk == 0.0
            })
        });
        let reference_speed = request.knot_dt.map_or(0.0, |dt| {
            let duration = dt[lane] * self.tables.spans() as f32;
            1.0 / (duration * duration)
        });
        let fixed = usize::from(self.config.reference && static_start) * 2;
        let mut base = if fixed > 0 {
            reference_speed
        } else {
            (0.5 * (high + low)).max(1.0e-12)
        };
        if fixed == 0 && reference_speed != 0.0 {
            let upper = (high - margin).max(low + margin);
            base = reference_speed.min(upper).max((low + margin).max(1.0e-12));
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(TrajectoryError::Infeasible { lane, what: "seed" });
        }
        Ok(Seed { base, fixed })
    }

    /// The typed effort failure of one lane at its slowest admissible motion.
    fn torque_failure(&self, lane: usize, lane_problem: &LaneProblem) -> TrajectoryError {
        let dof = self.config.dof;
        let points = self.tables.points();
        for point in 0..points {
            for joint in 0..dof {
                let index = point * dof + joint;
                let gravity = lane_problem.gravity[index];
                let lower = self.limits.effort_lower[joint];
                let upper = self.limits.effort_upper[joint];
                let slope = lane_problem.torque_speed[index];
                let unreachable = gravity < lower
                    || gravity > upper
                    || (slope != 0.0 && ((lower - gravity) / slope > (upper - gravity) / slope));
                if unreachable {
                    return TrajectoryError::TorqueInfeasible {
                        lane,
                        joint,
                        torque: gravity,
                        lower,
                        upper,
                    };
                }
            }
        }
        TrajectoryError::TorqueInfeasible {
            lane,
            joint: 0,
            torque: lane_problem.gravity[0],
            lower: self.limits.effort_lower[0],
            upper: self.limits.effort_upper[0],
        }
    }

    /// Freeze every jerk row's `sqrt(x)` at the seed profile, where it is one.
    fn seed_jerk_roots(&self, lane_problem: &mut LaneProblem, base: f32) {
        let root = base.sqrt();
        for value in &mut lane_problem.jerk_root {
            *value = root;
        }
    }

    /// Mark the cost nodes whose path has no motion at all.
    fn mark_stationary_nodes(&self, lane_problem: &mut LaneProblem) {
        let dof = self.config.dof;
        let points = self.tables.points();
        let plane = points * dof;
        for node in 0..self.config.num_intervals + 1 {
            lane_problem.stationary[node] = (0..dof).all(|joint| {
                let index = node * dof + joint;
                lane_problem.path[plane + index] == 0.0
                    && lane_problem.path[2 * plane + index] == 0.0
                    && lane_problem.path[3 * plane + index] == 0.0
            });
        }
    }

    /// Build every linear constraint row of one lane.
    fn build_rows(&self, lane_problem: &mut LaneProblem, base: f32, fixed: usize) {
        let dof = self.config.dof;
        let points = self.tables.points();
        let plane = points * dof;
        let basis = self.tables.basis();
        lane_problem.rows.clear();
        for point in 0..points {
            let first = self.tables.point_first()[point];
            let mut values = [0.0f32; CUBIC_SUPPORT];
            let mut slopes = [0.0f32; CUBIC_SUPPORT];
            let mut curvatures = [0.0f32; CUBIC_SUPPORT];
            for slot in 0..CUBIC_SUPPORT {
                values[slot] = basis[point * CUBIC_SUPPORT + slot];
                slopes[slot] = basis[(points + point) * CUBIC_SUPPORT + slot];
                curvatures[slot] = basis[(2 * points + point) * CUBIC_SUPPORT + slot];
            }
            let root = lane_problem.jerk_root[point];
            for joint in 0..dof {
                let index = point * dof + joint;
                let velocity = lane_problem.path[plane + index];
                let acceleration = lane_problem.path[2 * plane + index];
                let jerk = lane_problem.path[3 * plane + index];
                if !(point == 0 && fixed > 0) {
                    let limit = self.limits.velocity[joint];
                    let mut row = [0.0f32; CUBIC_SUPPORT];
                    for slot in 0..CUBIC_SUPPORT {
                        row[slot] = base * velocity * velocity * values[slot] / (limit * limit);
                    }
                    lane_problem.rows.push(Row {
                        first,
                        coeff: row,
                        bound: 1.0,
                    });
                    let limit = self.limits.acceleration[joint];
                    let mut row = [0.0f32; CUBIC_SUPPORT];
                    for (entry, (value, slope)) in
                        row.iter_mut().zip(values.iter().zip(slopes.iter()))
                    {
                        *entry = base * (acceleration * value + 0.5 * velocity * slope) / limit;
                    }
                    lane_problem.rows.push(Row {
                        first,
                        coeff: row,
                        bound: 1.0,
                    });
                    for entry in &mut row {
                        *entry = -*entry;
                    }
                    lane_problem.rows.push(Row {
                        first,
                        coeff: row,
                        bound: 1.0,
                    });
                    let scale = self.limits.effort_lower[joint]
                        .abs()
                        .max(self.limits.effort_upper[joint].abs())
                        .max(1.0e-12);
                    let gravity = lane_problem.gravity[index];
                    let mut row = [0.0f32; CUBIC_SUPPORT];
                    for (entry, (value, slope)) in
                        row.iter_mut().zip(values.iter().zip(slopes.iter()))
                    {
                        *entry = base
                            * (0.5 * lane_problem.torque_slope[index] * slope
                                + lane_problem.torque_speed[index] * value)
                            / scale;
                    }
                    lane_problem.rows.push(Row {
                        first,
                        coeff: row,
                        bound: (self.limits.effort_upper[joint] - gravity) / scale,
                    });
                    for entry in &mut row {
                        *entry = -*entry;
                    }
                    lane_problem.rows.push(Row {
                        first,
                        coeff: row,
                        bound: (gravity - self.limits.effort_lower[joint]) / scale,
                    });
                }
                let limit = self.limits.jerk[joint];
                let mut row = [0.0f32; CUBIC_SUPPORT];
                for (entry, ((value, slope), curvature)) in row
                    .iter_mut()
                    .zip(values.iter().zip(slopes.iter()).zip(curvatures.iter()))
                {
                    *entry = root
                        * (jerk * value + 1.5 * acceleration * slope + 0.5 * velocity * curvature)
                        / limit;
                }
                lane_problem.rows.push(Row {
                    first,
                    coeff: row,
                    bound: 1.0,
                });
                for entry in &mut row {
                    *entry = -*entry;
                }
                lane_problem.rows.push(Row {
                    first,
                    coeff: row,
                    bound: 1.0,
                });
            }
        }
        for control in 0..SPEED_CONTROLS {
            let first = control.min(SPEED_SPANS - 1);
            let mut coeff = [0.0f32; CUBIC_SUPPORT];
            coeff[control - first] = -1.0;
            lane_problem.rows.push(Row {
                first,
                coeff,
                bound: 0.0,
            });
        }
    }

    /// Run predictor-corrector iterations on the current row set.
    fn interior_point(
        &self,
        rows: &[Row],
        stationary: &[bool],
        interior: &mut InteriorPoint,
        fixed: usize,
        lane: usize,
    ) -> Result<(), TrajectoryError> {
        if rows.is_empty() {
            return Ok(());
        }
        let weight = 1.0 / (self.config.num_intervals + 1) as f32;
        for _ in 0..self.config.max_iterations {
            let mut gap = 0.0f32;
            let mut primal = 0.0f32;
            for (index, row) in rows.iter().enumerate() {
                gap += interior.slack[index] * interior.dual[index];
                primal = primal
                    .max((row.value(&interior.controls) + interior.slack[index] - row.bound).abs());
            }
            gap /= rows.len() as f32;
            if !gap.is_finite() {
                break;
            }
            if gap <= self.config.gap_tolerance && primal <= 1.0e-6 {
                break;
            }
            self.assemble(rows, stationary, interior, weight, fixed);
            if !self.factor(interior) {
                return Err(TrajectoryError::Infeasible {
                    lane,
                    what: "numerical",
                });
            }
            for value in interior.target.iter_mut() {
                *value = 0.0;
            }
            if !self.solve_step(rows, interior, fixed) {
                break;
            }
            let affine = fraction(&interior.step_slack, &interior.slack)
                .min(fraction(&interior.step_dual, &interior.dual));
            let mut gap_affine = 0.0;
            for index in 0..rows.len() {
                gap_affine += (interior.slack[index] + affine * interior.step_slack[index])
                    * (interior.dual[index] + affine * interior.step_dual[index]);
            }
            gap_affine /= rows.len() as f32;
            let ratio = if gap > 0.0 {
                (gap_affine / gap).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let centering = ratio * ratio * ratio * gap;
            for index in 0..rows.len() {
                interior.target[index] =
                    centering - interior.step_slack[index] * interior.step_dual[index];
            }
            if !self.solve_step(rows, interior, fixed) {
                break;
            }
            let step = fraction(&interior.step_slack, &interior.slack)
                .min(fraction(&interior.step_dual, &interior.dual))
                * STEP_FRACTION;
            if !step.is_finite() || step < 1.0e-10 {
                break;
            }
            for index in 0..SPEED_CONTROLS {
                interior.controls[index] += step * interior.step_controls[index];
            }
            for index in 0..rows.len() {
                interior.slack[index] += step * interior.step_slack[index];
                interior.dual[index] += step * interior.step_dual[index];
            }
        }
        for value in interior.controls.iter() {
            if !value.is_finite() || *value <= 0.0 {
                return Err(TrajectoryError::Infeasible {
                    lane,
                    what: "numerical",
                });
            }
        }
        Ok(())
    }

    /// Assemble the objective and constraint gradient and lower-triangular Hessian.
    fn assemble(
        &self,
        rows: &[Row],
        stationary: &[bool],
        interior: &mut InteriorPoint,
        weight: f32,
        fixed: usize,
    ) {
        interior.hessian.iter_mut().for_each(|value| *value = 0.0);
        interior.gradient = [0.0; SPEED_CONTROLS];
        let basis = self.tables.basis();
        for node in 0..self.config.num_intervals + 1 {
            if stationary[node] {
                continue;
            }
            let first = self.tables.point_first()[node];
            let mut values = [0.0f32; CUBIC_SUPPORT];
            values.copy_from_slice(&basis[node * CUBIC_SUPPORT..(node + 1) * CUBIC_SUPPORT]);
            let mut speed = 0.0;
            for (value, control) in values.iter().zip(interior.controls[first..].iter()) {
                speed += value * control;
            }
            let speed = speed.max(SPEED_FLOOR);
            let inverse = 1.0 / speed;
            let root = inverse.sqrt();
            let gradient = -0.5 * weight * inverse * root;
            let curvature = 0.75 * weight * inverse * inverse * root;
            for row in 0..CUBIC_SUPPORT {
                interior.gradient[first + row] += gradient * values[row];
                for column in 0..=row {
                    interior.hessian[(first + row) * SPEED_CONTROLS + first + column] +=
                        curvature * values[row] * values[column];
                }
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let slack = interior.slack[index].max(1.0e-12);
            let dual = interior.dual[index];
            let weight = dual / slack;
            for row_index in 0..CUBIC_SUPPORT {
                interior.gradient[row.first + row_index] += dual * row.coeff[row_index];
                for column in 0..=row_index {
                    interior.hessian
                        [(row.first + row_index) * SPEED_CONTROLS + row.first + column] +=
                        weight * row.coeff[row_index] * row.coeff[column];
                }
            }
        }
        for index in 0..fixed {
            for column in 0..SPEED_CONTROLS {
                interior.hessian[index * SPEED_CONTROLS + column] = 0.0;
                interior.hessian[column * SPEED_CONTROLS + index] = 0.0;
            }
            interior.hessian[index * SPEED_CONTROLS + index] = 1.0;
            interior.gradient[index] = 0.0;
        }
    }

    /// Factor the diagonal-scaled, lower-triangular normal matrix.
    fn factor(&self, interior: &mut InteriorPoint) -> bool {
        for index in 0..SPEED_CONTROLS {
            let diagonal = interior.hessian[index * SPEED_CONTROLS + index].max(1.0e-20);
            interior.scale[index] = diagonal.sqrt().recip();
        }
        for row in 0..SPEED_CONTROLS {
            for column in 0..=row {
                interior.factor[row * SPEED_CONTROLS + column] = interior.hessian
                    [row * SPEED_CONTROLS + column]
                    * interior.scale[row]
                    * interior.scale[column];
            }
        }
        for attempt in 0..3 {
            let jitter = if attempt == 0 {
                0.0
            } else {
                1.0e-8 * 10.0f32.powi(attempt)
            };
            let mut factor = interior.factor.clone();
            for index in 0..SPEED_CONTROLS {
                factor[index * SPEED_CONTROLS + index] += jitter;
            }
            if cholesky(&mut factor, SPEED_CONTROLS) {
                interior.factor = factor;
                return true;
            }
        }
        false
    }

    /// Solve one Newton system with the stored factor.
    fn solve_step(&self, rows: &[Row], interior: &mut InteriorPoint, fixed: usize) -> bool {
        interior.rhs = [0.0; SPEED_CONTROLS];
        for (index, value) in interior.rhs.iter_mut().enumerate() {
            *value = -interior.gradient[index];
        }
        for (index, row) in rows.iter().enumerate() {
            let slack = interior.slack[index].max(1.0e-12);
            let dual = interior.dual[index];
            let primal = row.value(&interior.controls) + interior.slack[index] - row.bound;
            let complementarity = interior.slack[index] * dual - interior.target[index];
            let scale = (complementarity - dual * primal) / slack;
            for (slot, coefficient) in row.coeff.iter().enumerate() {
                interior.rhs[row.first + slot] += scale * coefficient;
            }
        }
        for index in 0..fixed {
            interior.rhs[index] = 0.0;
        }
        for index in 0..SPEED_CONTROLS {
            interior.scaled[index] = interior.rhs[index] * interior.scale[index];
            interior.solution[index] = 0.0;
        }
        if !cholesky_solve(
            &interior.factor,
            SPEED_CONTROLS,
            &mut interior.scaled,
            &mut interior.solution,
        ) {
            return false;
        }
        for index in 0..SPEED_CONTROLS {
            interior.step_controls[index] = interior.solution[index] * interior.scale[index];
            if !interior.step_controls[index].is_finite() {
                return false;
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let slack = interior.slack[index].max(1.0e-12);
            let dual = interior.dual[index];
            let primal = row.value(&interior.controls) + interior.slack[index] - row.bound;
            let complementarity = interior.slack[index] * dual - interior.target[index];
            let directional = row.directional(&interior.step_controls);
            interior.step_slack[index] = -primal - directional;
            interior.step_dual[index] =
                (-complementarity + dual * primal + dual * directional) / slack;
        }
        true
    }

    /// Global slowdown that makes every sampled row satisfy its limit.
    ///
    /// Velocity scales with `sqrt(beta)`, acceleration, the dynamic torque term,
    /// and squared speed with `beta`, and jerk with `beta` to the three halves,
    /// so one scale removes every residual violation. A dynamic torque term that
    /// cannot be reconciled with its bound at any positive scale is a typed
    /// failure.
    fn feasible_scale(
        &self,
        lane: usize,
        lane_problem: &LaneProblem,
        timing: &[f32; SPEED_CONTROLS],
    ) -> Result<f32, TrajectoryError> {
        let dof = self.config.dof;
        let points = self.tables.points();
        let plane = points * dof;
        let basis = self.tables.basis();
        let mut beta = 1.0f32;
        for point in 0..points {
            let first = self.tables.point_first()[point];
            let mut speed = 0.0;
            let mut slope = 0.0;
            let mut curvature = 0.0;
            for slot in 0..CUBIC_SUPPORT {
                let control = timing[first + slot];
                speed += basis[point * CUBIC_SUPPORT + slot] * control;
                slope += basis[(points + point) * CUBIC_SUPPORT + slot] * control;
                curvature += basis[(2 * points + point) * CUBIC_SUPPORT + slot] * control;
            }
            let speed = speed.max(0.0);
            let root = speed.sqrt();
            for joint in 0..dof {
                let index = point * dof + joint;
                let velocity = (lane_problem.path[plane + index] * root).abs();
                let acceleration = (lane_problem.path[2 * plane + index] * speed
                    + 0.5 * lane_problem.path[plane + index] * slope)
                    .abs();
                let jerk = (root
                    * (lane_problem.path[3 * plane + index] * speed
                        + 1.5 * lane_problem.path[2 * plane + index] * slope
                        + 0.5 * lane_problem.path[plane + index] * curvature))
                    .abs();
                let ratio = velocity / self.limits.velocity[joint];
                if ratio > 1.0 {
                    beta = beta.min(1.0 / (ratio * ratio));
                }
                let ratio = acceleration / self.limits.acceleration[joint];
                if ratio > 1.0 {
                    beta = beta.min(1.0 / ratio);
                }
                let ratio = jerk / self.limits.jerk[joint];
                if ratio > 1.0 {
                    beta = beta.min((1.0 / ratio).powf(2.0 / 3.0));
                }
                let dynamic = 0.5 * lane_problem.torque_slope[index] * slope
                    + lane_problem.torque_speed[index] * speed;
                let torque = lane_problem.gravity[index] + dynamic;
                let lower = self.limits.effort_lower[joint];
                let upper = self.limits.effort_upper[joint];
                if torque > upper || torque < lower {
                    let allowed = if dynamic > 0.0 {
                        (upper - lane_problem.gravity[index]) / dynamic
                    } else if dynamic < 0.0 {
                        (lower - lane_problem.gravity[index]) / dynamic
                    } else {
                        return Err(TrajectoryError::TorqueInfeasible {
                            lane,
                            joint,
                            torque: lane_problem.gravity[index],
                            lower,
                            upper,
                        });
                    };
                    if !allowed.is_finite() || allowed <= 0.0 {
                        return Err(TrajectoryError::TorqueInfeasible {
                            lane,
                            joint,
                            torque,
                            lower,
                            upper,
                        });
                    }
                    beta = beta.min(allowed);
                }
            }
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(TrajectoryError::Infeasible {
                lane,
                what: "torque",
            });
        }
        Ok(beta.min(1.0))
    }

    /// Reconstruct states, integrate the time table, and re-check the limits.
    fn finish_lane(
        &self,
        lane: usize,
        request: &TimeOptRequest<'_>,
        lane_problem: &LaneProblem,
        timing: &[f32; SPEED_CONTROLS],
        intervals: usize,
        nodes: usize,
    ) -> Result<LaneOutput, TrajectoryError> {
        let dof = self.config.dof;
        let points = self.tables.points();
        let plane = points * dof;
        let basis = self.tables.basis();
        let mut output = LaneOutput {
            timing: *timing,
            time: vec![0.0; nodes],
            dt: vec![0.0; intervals],
            position: vec![0.0; nodes * dof],
            velocity: vec![0.0; nodes * dof],
            acceleration: vec![0.0; nodes * dof],
            jerk: vec![0.0; nodes * dof],
            torque: vec![0.0; nodes * dof],
            duration: 0.0,
        };
        for node in 0..nodes {
            let first = self.tables.point_first()[node];
            let mut speed = 0.0;
            let mut slope = 0.0;
            let mut curvature = 0.0;
            for slot in 0..CUBIC_SUPPORT {
                let control = timing[first + slot];
                speed += basis[node * CUBIC_SUPPORT + slot] * control;
                slope += basis[(points + node) * CUBIC_SUPPORT + slot] * control;
                curvature += basis[(2 * points + node) * CUBIC_SUPPORT + slot] * control;
            }
            let speed = speed.max(0.0);
            let root = speed.sqrt();
            for joint in 0..dof {
                let index = node * dof + joint;
                let source = node * dof + joint;
                output.position[index] = lane_problem.path[source];
                output.velocity[index] = lane_problem.path[plane + source] * root;
                output.acceleration[index] = lane_problem.path[2 * plane + source] * speed
                    + 0.5 * lane_problem.path[plane + source] * slope;
                output.jerk[index] = root
                    * (lane_problem.path[3 * plane + source] * speed
                        + 1.5 * lane_problem.path[2 * plane + source] * slope
                        + 0.5 * lane_problem.path[plane + source] * curvature);
            }
        }
        output.torque = self.inverse_dynamics(
            request.dynamics,
            &output.position,
            &output.velocity,
            &output.acceleration,
        )?;
        for interval in 0..intervals {
            let mut cell = 0.0f32;
            for node in 0..QUADRATURE_NODES {
                let row = interval * QUADRATURE_NODES + node;
                let first = self.tables.time_first()[row];
                let mut speed = 0.0;
                for slot in 0..CUBIC_SUPPORT {
                    speed +=
                        self.tables.time_basis()[row * CUBIC_SUPPORT + slot] * timing[first + slot];
                }
                cell += self.tables.time_weights()[node] / speed.max(SPEED_FLOOR).sqrt();
            }
            output.dt[interval] = cell / intervals as f32;
            output.time[interval + 1] = output.time[interval] + output.dt[interval];
        }
        output.duration = output.time[intervals];
        self.check_limits(lane, &output)?;
        Ok(output)
    }

    /// Reject a finished lane that still violates a sampled limit.
    fn check_limits(&self, lane: usize, output: &LaneOutput) -> Result<(), TrajectoryError> {
        let dof = self.config.dof;
        let nodes = self.config.num_intervals + 1;
        let tolerance = self.config.feasibility_tolerance;
        for node in 0..nodes {
            for joint in 0..dof {
                let index = node * dof + joint;
                for (what, value, limit) in [
                    (
                        "velocity",
                        output.velocity[index].abs(),
                        self.limits.velocity[joint],
                    ),
                    (
                        "acceleration",
                        output.acceleration[index].abs(),
                        self.limits.acceleration[joint],
                    ),
                    ("jerk", output.jerk[index].abs(), self.limits.jerk[joint]),
                ] {
                    if value > limit * (1.0 + tolerance) {
                        return Err(TrajectoryError::Infeasible { lane, what });
                    }
                }
                let torque = output.torque[index];
                let lower = self.limits.effort_lower[joint];
                let upper = self.limits.effort_upper[joint];
                if torque > upper * (1.0 + tolerance) || torque < lower * (1.0 + tolerance) {
                    return Err(TrajectoryError::TorqueInfeasible {
                        lane,
                        joint,
                        torque,
                        lower,
                        upper,
                    });
                }
            }
        }
        Ok(())
    }

    /// The documented zero-duration output of a stationary path.
    fn stationary_output(
        &self,
        dynamics: &Dynamics,
        lane_problem: &LaneProblem,
        start: &[f32],
    ) -> Result<LaneOutput, TrajectoryError> {
        let dof = self.config.dof;
        let nodes = self.config.num_intervals + 1;
        let plane = self.tables.points() * dof;
        let position = lane_problem.path[..plane].to_vec();
        let zeros = vec![0.0f32; plane];
        let torque = self.inverse_dynamics(dynamics, &position, &zeros, &zeros)?;
        let mut output = LaneOutput {
            timing: [0.0; SPEED_CONTROLS],
            time: vec![0.0; nodes],
            dt: vec![0.0; self.config.num_intervals],
            position: vec![0.0; nodes * dof],
            velocity: vec![0.0; nodes * dof],
            acceleration: vec![0.0; nodes * dof],
            jerk: vec![0.0; nodes * dof],
            torque: vec![0.0; nodes * dof],
            duration: 0.0,
        };
        for node in 0..nodes {
            for joint in 0..dof {
                output.position[node * dof + joint] = start[joint];
                output.torque[node * dof + joint] = torque[node * dof + joint];
            }
        }
        for joint in 0..dof {
            let torque = output.torque[joint];
            let lower = self.limits.effort_lower[joint];
            let upper = self.limits.effort_upper[joint];
            if torque < lower || torque > upper {
                return Err(TrajectoryError::TorqueInfeasible {
                    lane: 0,
                    joint,
                    torque,
                    lower,
                    upper,
                });
            }
        }
        Ok(output)
    }
}

fn dot(basis: &[f32; CUBIC_SUPPORT], values: &[f32; CUBIC_SUPPORT]) -> f32 {
    let mut sum = 0.0;
    for (weight, value) in basis.iter().zip(values.iter()) {
        sum += weight * value;
    }
    sum
}

fn fraction(step: &[f32], value: &[f32]) -> f32 {
    let mut bound = 1.0f32;
    for (direction, current) in step.iter().zip(value.iter()) {
        if *direction < 0.0 {
            bound = bound.min(-current / direction);
        }
    }
    bound.clamp(0.0, 1.0)
}

fn cholesky(matrix: &mut [f32], size: usize) -> bool {
    for row in 0..size {
        let mut pivot = matrix[row * size + row];
        for column in 0..row {
            pivot -= matrix[row * size + column] * matrix[row * size + column];
        }
        if !pivot.is_finite() || pivot <= 0.0 {
            return false;
        }
        let root = pivot.sqrt();
        matrix[row * size + row] = root;
        for lower in row + 1..size {
            let mut value = matrix[lower * size + row];
            for column in 0..row {
                value -= matrix[lower * size + column] * matrix[row * size + column];
            }
            matrix[lower * size + row] = value / root;
        }
    }
    true
}

fn cholesky_solve(matrix: &[f32], size: usize, rhs: &mut [f32], out: &mut [f32]) -> bool {
    for row in 0..size {
        let mut value = rhs[row];
        for column in 0..row {
            value -= matrix[row * size + column] * out[column];
        }
        out[row] = value / matrix[row * size + row];
    }
    for row in (0..size).rev() {
        let mut value = out[row];
        for column in row + 1..size {
            value -= matrix[column * size + row] * out[column];
        }
        out[row] = value / matrix[row * size + row];
        if !out[row].is_finite() {
            return false;
        }
    }
    true
}
