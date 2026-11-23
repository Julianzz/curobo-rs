// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Time-optimal seed fitting of dense graph paths onto TrajOpt action knots.
//!
//! A graph-planner polyline has no notion of time, so it cannot seed a B-spline
//! optimizer directly. This module reparameterizes each fixed-size polyline by
//! cumulative joint-space arc length, samples it over the executable interval of
//! the TrajOpt rollout, fits the analytic, acceleration-regularized least-squares
//! cubic through those samples, and then runs a fixed number of iteratively
//! reweighted least-squares (IRLS) updates that reduce the uniform timestep the
//! velocity, acceleration, and jerk limits require. A candidate is accepted only
//! when it strictly reduces that timestep.
//!
//! The port mirrors `curobo/_src/trajectory/trajectory_seed_fitter.py` and
//! `curobo/_src/curobolib/kernels/trajectory/seed_fitter/seed_fitter_kernel.cuh`;
//! `cpp_runtime/robot/src/trajectory_seed_fitter_runtime.cpp` performs the same
//! sequence of launches. Boundary conditions follow the TrajOpt forward kernel
//! exactly: the start state supplies position, velocity, acceleration, and jerk,
//! the goal is a position-only implicit goal (its derivatives are zero), and the
//! first and last `interpolation_steps` native intervals are stationary endpoint
//! padding. The fitted B-spline is cubic, matching [`crate::SplinePath`].
//!
//! Every value is `f32`. Because a cubic sample reads at most four consecutive
//! controls, every normal system is symmetric positive definite and banded
//! (bandwidth four, stored as six entries per row like the CUDA solve kernel).
//! The reference timestep enters only through the same power laws the C++ runtime
//! applies to its exported constants: start supports carry `knot_dt^k` and the
//! derivative basis rows carry `1 / knot_dt^k`. The acceleration normal is
//! trace-normalized against the position normal, so its weight is dimensionless
//! and the IRLS objective is scale-free. A resting start state (zero velocity,
//! acceleration, and jerk) therefore fits the same polygon and reports the same
//! required timestep at any reference interval, while a moving start state embeds
//! the physical derivatives times the interval and the fit follows them.

use crate::basis::{CUBIC_SUPPORT, cubic_basis};
use crate::boundary::{BoundaryState, goal_support, start_support};
use crate::error::TrajectoryError;
use crate::layout::{ControlSpace, MAX_SPLINE_KNOTS};
use curobo_types::{ShapeError, Tensor};

/// Lowest action-knot count the fitter accepts.
///
/// The final action control is an implicit-goal placeholder: once four controls
/// fit in the interior support window no native sample reads it, and a smaller
/// polygon would sample a value the fitter does not solve for.
pub const MIN_SEED_KNOTS: usize = 5;

/// Support slots of one cubic sample.
const SUPPORT: usize = CUBIC_SUPPORT;

/// Entries per row of every stored lower-band normal matrix.
///
/// Six covers every B-spline degree the forward kernel supports, so the banded
/// factorization mirrors it; the cubic system only fills four entries.
const NORMAL_BANDWIDTH: usize = 6;

/// Smallest timestep the forward kernel substitutes for a non-positive interval.
const DT_FLOOR: f32 = 1.0e-6;

/// Total path length below which arc-length resampling holds the first sample.
const DEGENERATE_LENGTH: f32 = 1.0e-8;

/// Floor applied to a Cholesky pivot instead of failing.
const PIVOT_FLOOR: f32 = 1.0e-20;

/// Floor applied to the normalized derivative trace.
const TRACE_FLOOR: f32 = 1.0e-12;

/// Fixed-shape configuration of one seed fitter.
///
/// The defaults match `BSplineTimeOptimalSeedFitterCfg`. A TrajOpt caller uses an
/// action count in `12..=1024` and the interpolation density of its
/// [`crate::SplineLayout`]; [`SeedFitConfig::new`] takes those numbers with the
/// production regularization values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeedFitConfig {
    /// Action knots produced per lane, including the implicit-goal placeholder.
    pub n_knots: usize,
    /// Native samples per spline span.
    pub interpolation_steps: usize,
    /// Control space of the fitted actions; only cubic B-spline controls are fitted.
    pub control_space: ControlSpace,
    /// Fixed number of independent paths fitted together.
    pub num_lanes: usize,
    /// Position coordinates per path.
    pub dof: usize,
    /// Relative diagonal jitter applied to the normal matrix.
    pub regularization: f32,
    /// Dimensionless acceleration penalty of the geometric fit.
    pub acceleration_regularization: f32,
    /// Reference per-sample timestep the boundary constraints use.
    ///
    /// The start supports scale with `trajectory_dt^k`, so a moving start state
    /// fits a different polygon at another interval, and the reported required
    /// timestep is the physical requirement of the fitted polygon.
    pub trajectory_dt: f32,
    /// Fixed number of reweighted least-squares updates.
    pub irls_iterations: usize,
    /// Strength of the normalized derivative objective.
    pub timing_regularization: f32,
    /// Penalty on movement away from the accepted knots.
    pub trust_region_regularization: f32,
    /// Positive floor used when building IRLS weights.
    pub irls_epsilon: f32,
    /// Safety margin applied to the reported required timestep.
    pub dt_epsilon: f32,
}

impl SeedFitConfig {
    /// Build a cubic configuration with the production regularization defaults.
    ///
    /// # Errors
    ///
    /// Returns the same validation errors as [`SeedFitter::new`].
    pub fn new(
        n_knots: usize,
        interpolation_steps: usize,
        num_lanes: usize,
        dof: usize,
    ) -> Result<Self, TrajectoryError> {
        Self {
            n_knots,
            interpolation_steps,
            num_lanes,
            dof,
            ..Self::default()
        }
        .validated()
    }

    /// Number of native samples produced for this layout.
    ///
    /// `(n_knots + degree + 1) * interpolation_steps + 1`, matching
    /// [`crate::SplineLayout::native_horizon`].
    #[must_use]
    pub fn native_horizon(&self) -> usize {
        self.control_space
            .spline_total_interpolation_steps(self.n_knots, self.interpolation_steps)
    }

    /// Require a representation this crate can fit.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidControlCount`] outside
    /// `MIN_SEED_KNOTS..=MAX_SPLINE_KNOTS` and [`TrajectoryError::InvalidValue`]
    /// for an unsupported control space, a zero dimension, a negative
    /// regularization, or a non-positive timestep.
    fn validate(&self) -> Result<(), TrajectoryError> {
        if self.control_space != ControlSpace::BSpline3 {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.control_space",
                detail: format!(
                    "only cubic B-spline controls are fitted, got {:?}",
                    self.control_space
                ),
            });
        }
        if !(MIN_SEED_KNOTS..=MAX_SPLINE_KNOTS).contains(&self.n_knots) {
            return Err(TrajectoryError::InvalidControlCount {
                min: MIN_SEED_KNOTS,
                max: MAX_SPLINE_KNOTS,
                count: self.n_knots,
            });
        }
        for (what, value) in [
            ("seed_fit.interpolation_steps", self.interpolation_steps),
            ("seed_fit.num_lanes", self.num_lanes),
            ("seed_fit.dof", self.dof),
            ("seed_fit.irls_iterations", self.irls_iterations),
        ] {
            if value < 1 {
                return Err(TrajectoryError::InvalidValue {
                    what,
                    detail: "must be at least one".to_owned(),
                });
            }
        }
        for (what, value) in [
            ("seed_fit.regularization", self.regularization),
            (
                "seed_fit.acceleration_regularization",
                self.acceleration_regularization,
            ),
            ("seed_fit.timing_regularization", self.timing_regularization),
            (
                "seed_fit.trust_region_regularization",
                self.trust_region_regularization,
            ),
            ("seed_fit.dt_epsilon", self.dt_epsilon),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(TrajectoryError::InvalidValue {
                    what,
                    detail: "must be finite and non-negative".to_owned(),
                });
            }
        }
        if !self.irls_epsilon.is_finite() || self.irls_epsilon <= 0.0 {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.irls_epsilon",
                detail: "must be finite and positive".to_owned(),
            });
        }
        if !self.trajectory_dt.is_finite() || self.trajectory_dt <= 0.0 {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.trajectory_dt",
                detail: "must be finite and positive".to_owned(),
            });
        }
        if self.native_horizon() < 2 * self.interpolation_steps + 2 {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.native_horizon",
                detail: "the rollout horizon is too short for endpoint padding".to_owned(),
            });
        }
        Ok(())
    }

    fn validated(self) -> Result<Self, TrajectoryError> {
        self.validate()?;
        Ok(self)
    }
}

impl Default for SeedFitConfig {
    /// Twelve action knots, four native samples per span, one lane, one joint.
    fn default() -> Self {
        Self {
            n_knots: 12,
            interpolation_steps: 4,
            control_space: ControlSpace::BSpline3,
            num_lanes: 1,
            dof: 1,
            regularization: 1.0e-6,
            acceleration_regularization: 5.0e-1,
            trajectory_dt: 1.0,
            irls_iterations: 2,
            timing_regularization: 10.0,
            trust_region_regularization: 5.0e-2,
            irls_epsilon: 1.0e-6,
            dt_epsilon: 1.0e-3,
        }
    }
}

/// Per-coordinate derivative limits of the fitted trajectory.
///
/// Every limit must be finite and positive: a non-positive limit gives the
/// timestep objective no meaning.
#[derive(Clone, Debug, PartialEq)]
pub struct SeedFitLimits {
    max_velocity: Vec<f32>,
    max_acceleration: Vec<f32>,
    max_jerk: Vec<f32>,
}

impl SeedFitLimits {
    /// Build limits from one value per joint.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] for mismatched, empty,
    /// non-finite, or non-positive limits.
    pub fn new(
        max_velocity: &[f32],
        max_acceleration: &[f32],
        max_jerk: &[f32],
    ) -> Result<Self, TrajectoryError> {
        if max_velocity.is_empty()
            || max_velocity.len() != max_acceleration.len()
            || max_velocity.len() != max_jerk.len()
        {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.limits",
                detail: format!(
                    "velocity, acceleration, and jerk limits must share one non-empty length, found {}/{}/{}",
                    max_velocity.len(),
                    max_acceleration.len(),
                    max_jerk.len()
                ),
            });
        }
        for (what, values) in [
            ("seed_fit.max_velocity", max_velocity),
            ("seed_fit.max_acceleration", max_acceleration),
            ("seed_fit.max_jerk", max_jerk),
        ] {
            if values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            {
                return Err(TrajectoryError::InvalidValue {
                    what,
                    detail: "limits must be finite and positive".to_owned(),
                });
            }
        }
        Ok(Self {
            max_velocity: max_velocity.to_vec(),
            max_acceleration: max_acceleration.to_vec(),
            max_jerk: max_jerk.to_vec(),
        })
    }

    /// Velocity limit per joint.
    #[must_use]
    pub fn max_velocity(&self) -> &[f32] {
        &self.max_velocity
    }

    /// Acceleration limit per joint.
    #[must_use]
    pub fn max_acceleration(&self) -> &[f32] {
        &self.max_acceleration
    }

    /// Jerk limit per joint.
    #[must_use]
    pub fn max_jerk(&self) -> &[f32] {
        &self.max_jerk
    }
}

/// One fit request: dense graph paths, start states, and goal positions.
///
/// `target_position` is `[num_lanes, native_horizon, dof]` and holds the dense
/// graph polyline; it is reparameterized by arc length, so its own sample spacing
/// is irrelevant. `start` is lane-major `[num_lanes * dof]`, and `goal_position`
/// has the same layout. The goal state is a position only: the implicit goal
/// carries zero velocity, acceleration, and jerk, as the Python fitter supplies.
#[derive(Clone, Copy, Debug)]
pub struct SeedFitRequest<'a> {
    /// Dense graph paths with shape `[num_lanes, native_horizon, dof]`.
    pub target_position: &'a Tensor,
    /// Start position and derivatives with `num_lanes * dof` entries.
    pub start: &'a [BoundaryState],
    /// Goal position with `num_lanes * dof` entries.
    pub goal_position: &'a [f32],
}

/// Fitted action knots and the uniform timestep they require.
#[derive(Clone, Debug)]
pub struct SeedFitOutput {
    knots: Tensor,
    required_dt: Vec<f32>,
}

impl SeedFitOutput {
    /// Fitted action knots with shape `[num_lanes, n_knots, dof]`.
    ///
    /// Every lane's final knot equals its goal position.
    #[must_use]
    pub fn knots(&self) -> &Tensor {
        &self.knots
    }

    /// One required uniform timestep per lane, including the `dt_epsilon` margin.
    #[must_use]
    pub fn required_dt(&self) -> &[f32] {
        &self.required_dt
    }

    /// Consume the output into its knots and timesteps.
    #[must_use]
    pub fn into_parts(self) -> (Tensor, Vec<f32>) {
        (self.knots, self.required_dt)
    }
}

/// Boundary role of one native sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Boundary {
    /// Interior span: every support slot is a free control.
    Interior,
    /// Start-boundary span: leading support slots are start-state fixed knots.
    Start,
    /// Implicit-goal span: trailing support slots are goal fixed knots.
    Goal,
}

/// Replacement of sample support slots by fixed boundary knots.
#[derive(Clone, Copy, Debug)]
struct Substitution {
    first_slot: usize,
    first_fixed: usize,
    count: usize,
}

/// One native sample of the fitted spline.
///
/// `controls` names the free control each support slot reads; `position` and the
/// derivative rows are the cubic basis at the sample's span coordinate, with the
/// derivative rows already scaled by `1 / knot_dt^k`.
#[derive(Clone, Copy, Debug)]
struct Sample {
    boundary: Boundary,
    substitution: Option<Substitution>,
    position: [f32; SUPPORT],
    velocity: [f32; SUPPORT],
    acceleration: [f32; SUPPORT],
    jerk: [f32; SUPPORT],
    controls: [Option<usize>; SUPPORT],
}

/// One lane's per-sample position and derivative buffers.
///
/// Positions are needed only for the boundary rollout; the fitter passes one
/// scratch buffer for rollouts whose positions it does not read.
struct LaneDerivatives<'a> {
    position: &'a mut [f32],
    velocity: &'a mut [f32],
    acceleration: &'a mut [f32],
    jerk: &'a mut [f32],
}

/// Reusable per-call storage of one fixed-shape fitter.
#[derive(Debug)]
struct Workspace {
    arc_progress: Vec<f32>,
    target: Vec<f32>,
    boundary_position: Vec<f32>,
    boundary_velocity: Vec<f32>,
    boundary_acceleration: Vec<f32>,
    boundary_jerk: Vec<f32>,
    residual: Vec<f32>,
    scratch_position: Vec<f32>,
    current_knots: Vec<f32>,
    current_velocity: Vec<f32>,
    current_acceleration: Vec<f32>,
    current_jerk: Vec<f32>,
    current_dt: Vec<f32>,
    candidate_knots: Vec<f32>,
    candidate_velocity: Vec<f32>,
    candidate_acceleration: Vec<f32>,
    candidate_jerk: Vec<f32>,
    candidate_dt: Vec<f32>,
    derivative_scale: Vec<f32>,
    band: Vec<f32>,
    rhs: Vec<f32>,
}

impl Workspace {
    fn new(config: &SeedFitConfig, native: usize) -> Result<Self, TrajectoryError> {
        let dof = config.dof;
        let state_len = checked_product(config.num_lanes, native, "seed_fit.state_values")?;
        let state_len = checked_product(state_len, dof, "seed_fit.state_values")?;
        let knot_len = checked_product(config.num_lanes, config.n_knots, "seed_fit.knot_values")?;
        let knot_len = checked_product(knot_len, dof, "seed_fit.knot_values")?;
        let free = config.n_knots - 1;
        Ok(Self {
            arc_progress: arc_progress(native, config.interpolation_steps)?,
            target: vec![0.0; state_len],
            boundary_position: vec![0.0; state_len],
            boundary_velocity: vec![0.0; state_len],
            boundary_acceleration: vec![0.0; state_len],
            boundary_jerk: vec![0.0; state_len],
            residual: vec![0.0; state_len],
            scratch_position: vec![0.0; checked_product(native, dof, "seed_fit.state_values")?],
            current_knots: vec![0.0; knot_len],
            current_velocity: vec![0.0; state_len],
            current_acceleration: vec![0.0; state_len],
            current_jerk: vec![0.0; state_len],
            current_dt: vec![0.0; config.num_lanes],
            candidate_knots: vec![0.0; knot_len],
            candidate_velocity: vec![0.0; state_len],
            candidate_acceleration: vec![0.0; state_len],
            candidate_jerk: vec![0.0; state_len],
            candidate_dt: vec![0.0; config.num_lanes],
            derivative_scale: vec![0.0; config.num_lanes],
            band: vec![0.0; checked_product(free, NORMAL_BANDWIDTH, "seed_fit.normal_band")?],
            rhs: vec![0.0; free],
        })
    }
}

/// Lane-local inputs of one IRLS surrogate.
struct IrlsInputs<'a> {
    residual: &'a [f32],
    boundary_velocity: &'a [f32],
    boundary_acceleration: &'a [f32],
    boundary_jerk: &'a [f32],
    current_velocity: &'a [f32],
    current_acceleration: &'a [f32],
    current_knots: &'a [f32],
    goal: &'a [f32],
}

/// Immutable operator of one layout, borrowed by a fit.
struct Operator<'a> {
    config: &'a SeedFitConfig,
    limits: &'a SeedFitLimits,
    samples: &'a [Sample],
    path_normal: &'a [f32],
    init_factor: &'a [f32],
    path_normal_trace: f32,
    path_diagonal_scale: f32,
    scaled_acceleration_regularization: f32,
}

impl Operator<'_> {
    fn dof(&self) -> usize {
        self.config.dof
    }

    fn free(&self) -> usize {
        self.config.n_knots - 1
    }

    fn knot_dt(&self) -> f32 {
        self.config.trajectory_dt.max(DT_FLOOR) * self.config.interpolation_steps as f32
    }

    /// Roll one lane out with the forward kernel's boundary conventions.
    fn rollout_lane(
        &self,
        controls: &[f32],
        start: &[BoundaryState],
        goal: &[f32],
        out: LaneDerivatives<'_>,
    ) {
        let dof = self.dof();
        let knot_dt = self.knot_dt();
        for (h, sample) in self.samples.iter().enumerate() {
            for joint in 0..dof {
                let mut support = [0.0f32; SUPPORT];
                for (slot, entry) in sample.controls.iter().enumerate() {
                    if let Some(control) = entry {
                        support[slot] = controls.get(control * dof + joint).copied().unwrap_or(0.0);
                    }
                }
                let (offset, fixed) = match sample.boundary {
                    Boundary::Interior => (0.0, None),
                    Boundary::Start => (
                        start[joint].position,
                        Some(start_support(
                            BoundaryState {
                                position: 0.0,
                                velocity: start[joint].velocity,
                                acceleration: start[joint].acceleration,
                                jerk: start[joint].jerk,
                            },
                            knot_dt,
                        )),
                    ),
                    Boundary::Goal => (
                        goal[joint],
                        Some(goal_support(
                            BoundaryState {
                                position: 0.0,
                                velocity: 0.0,
                                acceleration: 0.0,
                                jerk: 0.0,
                            },
                            knot_dt,
                        )),
                    ),
                };
                if sample.boundary != Boundary::Interior {
                    for value in &mut support {
                        *value -= offset;
                    }
                }
                if let (Some(fixed), Some(substitution)) = (fixed, sample.substitution) {
                    for index in 0..substitution.count {
                        support[substitution.first_slot + index] =
                            fixed[substitution.first_fixed + index];
                    }
                }
                let index = h * dof + joint;
                out.position[index] = offset + dot(&sample.position, &support);
                out.velocity[index] = dot(&sample.velocity, &support);
                out.acceleration[index] = dot(&sample.acceleration, &support);
                out.jerk[index] = dot(&sample.jerk, &support);
            }
        }
    }

    /// Right-hand side of the geometric fit for one lane/joint pair.
    fn init_rhs(
        &self,
        joint: usize,
        residual: &[f32],
        boundary_acceleration: &[f32],
        rhs: &mut [f32],
    ) {
        let dof = self.dof();
        let acceleration_weight = self.scaled_acceleration_regularization;
        for (h, sample) in self.samples.iter().enumerate() {
            let state = h * dof + joint;
            let weight = acceleration_weight * boundary_acceleration[state];
            for (slot, entry) in sample.controls.iter().enumerate() {
                if let Some(control) = entry {
                    rhs[*control] += sample.position[slot] * residual[state]
                        - sample.acceleration[slot] * weight;
                }
            }
        }
    }

    /// Uniform timestep one lane's derivatives require at the reference interval.
    fn required_dt(&self, velocity: &[f32], acceleration: &[f32], jerk: &[f32]) -> f32 {
        let scale = required_timestep(
            velocity,
            acceleration,
            jerk,
            self.limits.max_velocity(),
            self.limits.max_acceleration(),
            self.limits.max_jerk(),
        );
        scale * self.config.trajectory_dt * (1.0 + self.config.dt_epsilon)
    }

    /// Normalized derivative weight of one lane's IRLS objective.
    fn derivative_scale(&self, velocity: &[f32], acceleration: &[f32]) -> f32 {
        let dof = self.dof();
        let epsilon = self.config.irls_epsilon;
        let mut trace = 0.0f32;
        for (h, sample) in self.samples.iter().enumerate() {
            for joint in 0..dof {
                let index = h * dof + joint;
                let max_velocity = self.limits.max_velocity()[joint];
                let max_acceleration = self.limits.max_acceleration()[joint];
                let max_jerk = self.limits.max_jerk()[joint];
                let inverse_velocity_squared = 1.0 / (max_velocity * max_velocity);
                let inverse_acceleration_squared = 1.0 / (max_acceleration * max_acceleration);
                let inverse_jerk_squared = 1.0 / (max_jerk * max_jerk);
                let velocity_ratio = (velocity[index] / max_velocity).abs().max(epsilon);
                let acceleration_ratio =
                    (acceleration[index] / max_acceleration).abs().max(epsilon);
                let velocity_squared = velocity_ratio * velocity_ratio;
                let velocity_weight =
                    3.0 * velocity_squared * velocity_squared * inverse_velocity_squared;
                let acceleration_weight = 1.5 * acceleration_ratio * inverse_acceleration_squared;
                let mut squared = [0.0f32; 3];
                for slot in 0..SUPPORT {
                    if sample.controls[slot].is_none() {
                        continue;
                    }
                    squared[0] += sample.velocity[slot] * sample.velocity[slot];
                    squared[1] += sample.acceleration[slot] * sample.acceleration[slot];
                    squared[2] += sample.jerk[slot] * sample.jerk[slot];
                }
                trace += velocity_weight * squared[0];
                trace += acceleration_weight * squared[1];
                trace += inverse_jerk_squared * squared[2];
            }
        }
        let trace = trace / dof as f32;
        self.config.timing_regularization * self.path_normal_trace / trace.max(TRACE_FLOOR)
    }

    /// Assemble and solve one banded IRLS surrogate into `candidate`.
    fn solve_irls_step(
        &self,
        joint: usize,
        inputs: &IrlsInputs<'_>,
        scale: f32,
        band: &mut [f32],
        rhs: &mut [f32],
        candidate: &mut [f32],
    ) {
        let dof = self.dof();
        let free = self.free();
        let steps = self.config.interpolation_steps;
        let native = self.config.native_horizon();
        let regularization = self.config.regularization;
        let trust_region = self.config.trust_region_regularization;
        let epsilon = self.config.irls_epsilon;
        let max_velocity = self.limits.max_velocity()[joint];
        let max_acceleration = self.limits.max_acceleration()[joint];
        let max_jerk = self.limits.max_jerk()[joint];
        let inverse_velocity_squared = 1.0 / (max_velocity * max_velocity);
        let inverse_acceleration_squared = 1.0 / (max_acceleration * max_acceleration);
        let inverse_jerk_squared = 1.0 / (max_jerk * max_jerk);
        band.copy_from_slice(self.path_normal);
        for row in 0..free {
            let mut derivative_normal = [0.0f32; NORMAL_BANDWIDTH];
            let mut path_rhs = 0.0f32;
            let mut derivative_rhs = 0.0f32;
            let first_step = (row + 1) * steps;
            let end_step = native.min((row + NORMAL_BANDWIDTH + 1) * steps);
            for (h, sample) in self
                .samples
                .iter()
                .enumerate()
                .take(end_step)
                .skip(first_step)
            {
                let Some(row_slot) = sample.controls.iter().position(|entry| *entry == Some(row))
                else {
                    continue;
                };
                let state = h * dof + joint;
                let velocity_ratio = (inputs.current_velocity[state] / max_velocity)
                    .abs()
                    .max(epsilon);
                let acceleration_ratio = (inputs.current_acceleration[state] / max_acceleration)
                    .abs()
                    .max(epsilon);
                let velocity_squared = velocity_ratio * velocity_ratio;
                let velocity_weight =
                    3.0 * velocity_squared * velocity_squared * inverse_velocity_squared;
                let acceleration_weight = 1.5 * acceleration_ratio * inverse_acceleration_squared;
                let velocity_row = sample.velocity[row_slot];
                let acceleration_row = sample.acceleration[row_slot];
                let jerk_row = sample.jerk[row_slot];
                derivative_rhs -= velocity_row * velocity_weight * inputs.boundary_velocity[state]
                    + acceleration_row * acceleration_weight * inputs.boundary_acceleration[state]
                    + jerk_row * inverse_jerk_squared * inputs.boundary_jerk[state];
                path_rhs += inputs.residual[state] * sample.position[row_slot];
                for (slot, entry) in sample.controls.iter().enumerate() {
                    let Some(column) = *entry else { continue };
                    if column > row || row - column >= NORMAL_BANDWIDTH {
                        continue;
                    }
                    let value = velocity_row * velocity_weight * sample.velocity[slot]
                        + acceleration_row * acceleration_weight * sample.acceleration[slot]
                        + jerk_row * inverse_jerk_squared * sample.jerk[slot];
                    derivative_normal[row - column] += value;
                }
            }
            for (offset, value) in derivative_normal.iter().enumerate() {
                if offset <= row {
                    band[row * NORMAL_BANDWIDTH + offset] += scale * value;
                }
            }
            band[row * NORMAL_BANDWIDTH] +=
                (regularization + trust_region) * self.path_diagonal_scale;
            rhs[row] = path_rhs
                + scale * derivative_rhs
                + trust_region * self.path_diagonal_scale * inputs.current_knots[row * dof + joint];
        }
        factor_band(free, band);
        solve_band(free, band, rhs);
        for row in 0..free {
            candidate[row * dof + joint] = rhs[row];
        }
        candidate[free * dof + joint] = inputs.goal[joint];
    }
}

/// Fixed-shape paired-candidate seed fitter.
///
/// An instance owns the constant B-spline operator of one layout and reuses its
/// sample-sided work buffers across fits, so [`SeedFitter::fit`] takes `&mut self`:
/// one instance does not run concurrent fits. Create it once per robot/task
/// configuration and reuse it, as the C++ runtime does.
///
/// A fit is returned only when its accepted trajectory is executable at
/// [`SeedFitConfig::trajectory_dt`]; otherwise it fails with
/// [`TrajectoryError::InfeasibleDt`] carrying both intervals. The Python fitter
/// reports the required timestep instead of failing, so a caller that wants to
/// time-scale afterwards should read that error as the request to slow down.
#[derive(Debug)]
pub struct SeedFitter {
    config: SeedFitConfig,
    limits: SeedFitLimits,
    samples: Vec<Sample>,
    path_normal: Vec<f32>,
    init_factor: Vec<f32>,
    path_normal_trace: f32,
    path_diagonal_scale: f32,
    scaled_acceleration_regularization: f32,
    workspace: Workspace,
}

impl SeedFitter {
    /// Build the fixed operator of one layout.
    ///
    /// Construction performs every layout-dependent computation once: the sample
    /// table with its scaled basis rows, the acceleration-normalized geometric
    /// normal, and its Cholesky factor. Fits only assemble right-hand sides and
    /// run banded solves.
    ///
    /// # Errors
    ///
    /// Returns the [`SeedFitConfig`] validation errors,
    /// [`TrajectoryError::InvalidValue`] when the limits do not have `dof`
    /// entries or a workspace length overflows `usize`.
    pub fn new(config: SeedFitConfig, limits: SeedFitLimits) -> Result<Self, TrajectoryError> {
        config.validate()?;
        if limits.max_velocity.len() != config.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.limits",
                detail: format!(
                    "expected one limit per joint, found {} for {} joints",
                    limits.max_velocity.len(),
                    config.dof
                ),
            });
        }
        let native = config.native_horizon();
        let free = config.n_knots - 1;
        let samples = build_samples(&config, native);
        let (position_trace, acceleration_trace) = basis_traces(&samples);
        let mut position_normal = vec![0.0f32; free * NORMAL_BANDWIDTH];
        accumulate_normal(&mut position_normal, &samples, None);
        let mut path_normal_trace = 0.0;
        for row in 0..free {
            path_normal_trace += position_normal[row * NORMAL_BANDWIDTH];
        }
        let path_diagonal_scale = path_normal_trace / free as f32;
        let scaled_acceleration_regularization = if config.acceleration_regularization > 0.0 {
            if acceleration_trace <= 0.0 {
                return Err(TrajectoryError::InvalidValue {
                    what: "seed_fit.acceleration_regularization",
                    detail: "the layout has an empty acceleration basis".to_owned(),
                });
            }
            config.acceleration_regularization * position_trace / acceleration_trace
        } else {
            0.0
        };
        let mut normal = vec![0.0f32; free * NORMAL_BANDWIDTH];
        accumulate_normal(
            &mut normal,
            &samples,
            Some(scaled_acceleration_regularization),
        );
        if config.regularization != 0.0 {
            for row in 0..free {
                normal[row * NORMAL_BANDWIDTH] += config.regularization * path_diagonal_scale;
            }
        }
        factor_band(free, &mut normal);
        let workspace = Workspace::new(&config, native)?;
        Ok(Self {
            config,
            limits,
            samples,
            path_normal: position_normal,
            init_factor: normal,
            path_normal_trace,
            path_diagonal_scale,
            scaled_acceleration_regularization,
            workspace,
        })
    }

    /// Layout this fitter was constructed for.
    #[must_use]
    pub const fn config(&self) -> &SeedFitConfig {
        &self.config
    }

    /// Derivative limits this fitter scores timesteps against.
    #[must_use]
    pub const fn limits(&self) -> &SeedFitLimits {
        &self.limits
    }

    /// Native samples produced for this layout.
    #[must_use]
    pub fn native_horizon(&self) -> usize {
        self.config.native_horizon()
    }

    /// Fit dense graph paths into action knots and their required timestep.
    ///
    /// Each lane is fitted independently: its polyline is reparameterized by
    /// cumulative joint-space arc length over the executable interval, the affine
    /// acceleration-regularized fit initializes the controls, and
    /// [`SeedFitConfig::irls_iterations`] reweighted updates are accepted only when
    /// they strictly reduce the required timestep. Returned storage is owned by the
    /// output and is not aliased by the next fit.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::Type`] for a mis-shaped target path,
    /// [`TrajectoryError::InvalidValue`] for boundary vectors of the wrong length
    /// or non-finite inputs, and [`TrajectoryError::InfeasibleDt`] when the
    /// accepted trajectory needs a larger uniform timestep than
    /// [`SeedFitConfig::trajectory_dt`].
    pub fn fit(&mut self, request: &SeedFitRequest<'_>) -> Result<SeedFitOutput, TrajectoryError> {
        self.validate_request(request)?;
        let lanes = self.config.num_lanes;
        let dof = self.config.dof;
        let knot_count = self.config.n_knots;
        let native = self.native_horizon();
        let free = knot_count - 1;
        let state_len = native * dof;
        let knot_len = knot_count * dof;
        let operator = Operator {
            config: &self.config,
            limits: &self.limits,
            samples: &self.samples,
            path_normal: &self.path_normal,
            init_factor: &self.init_factor,
            path_normal_trace: self.path_normal_trace,
            path_diagonal_scale: self.path_diagonal_scale,
            scaled_acceleration_regularization: self.scaled_acceleration_regularization,
        };
        let ws = &mut self.workspace;

        resample_by_arc_length_into(
            request.target_position.data(),
            &ws.arc_progress,
            lanes,
            native,
            dof,
            &mut ws.target,
        )?;

        for lane in 0..lanes {
            let start = &request.start[lane * dof..(lane + 1) * dof];
            let goal = &request.goal_position[lane * dof..(lane + 1) * dof];
            let state = lane * state_len..(lane + 1) * state_len;
            operator.rollout_lane(
                &[],
                start,
                goal,
                LaneDerivatives {
                    position: &mut ws.boundary_position[state.clone()],
                    velocity: &mut ws.boundary_velocity[state.clone()],
                    acceleration: &mut ws.boundary_acceleration[state.clone()],
                    jerk: &mut ws.boundary_jerk[state.clone()],
                },
            );
            for index in state.clone() {
                ws.residual[index] = ws.target[index] - ws.boundary_position[index];
            }
        }

        for lane in 0..lanes {
            let goal = &request.goal_position[lane * dof..(lane + 1) * dof];
            let state = lane * state_len..(lane + 1) * state_len;
            for (joint, goal_value) in goal.iter().enumerate().take(dof) {
                ws.rhs.fill(0.0);
                operator.init_rhs(
                    joint,
                    &ws.residual[state.clone()],
                    &ws.boundary_acceleration[state.clone()],
                    &mut ws.rhs,
                );
                solve_band(free, operator.init_factor, &mut ws.rhs);
                for row in 0..free {
                    ws.current_knots[(lane * knot_count + row) * dof + joint] = ws.rhs[row];
                }
                ws.current_knots[(lane * knot_count + free) * dof + joint] = *goal_value;
            }
        }

        for lane in 0..lanes {
            let start = &request.start[lane * dof..(lane + 1) * dof];
            let goal = &request.goal_position[lane * dof..(lane + 1) * dof];
            let state = lane * state_len..(lane + 1) * state_len;
            let knots = lane * knot_len..(lane + 1) * knot_len;
            operator.rollout_lane(
                &ws.current_knots[knots],
                start,
                goal,
                LaneDerivatives {
                    position: &mut ws.scratch_position[..],
                    velocity: &mut ws.current_velocity[state.clone()],
                    acceleration: &mut ws.current_acceleration[state.clone()],
                    jerk: &mut ws.current_jerk[state.clone()],
                },
            );
            ws.current_dt[lane] = operator.required_dt(
                &ws.current_velocity[state.clone()],
                &ws.current_acceleration[state.clone()],
                &ws.current_jerk[state.clone()],
            );
        }

        for _ in 0..self.config.irls_iterations {
            for lane in 0..lanes {
                let state = lane * state_len..(lane + 1) * state_len;
                ws.derivative_scale[lane] = operator.derivative_scale(
                    &ws.current_velocity[state.clone()],
                    &ws.current_acceleration[state.clone()],
                );
            }
            for lane in 0..lanes {
                let goal = &request.goal_position[lane * dof..(lane + 1) * dof];
                let state = lane * state_len..(lane + 1) * state_len;
                let knots = lane * knot_len..(lane + 1) * knot_len;
                let scale = ws.derivative_scale[lane];
                for joint in 0..dof {
                    ws.rhs.fill(0.0);
                    operator.solve_irls_step(
                        joint,
                        &IrlsInputs {
                            residual: &ws.residual[state.clone()],
                            boundary_velocity: &ws.boundary_velocity[state.clone()],
                            boundary_acceleration: &ws.boundary_acceleration[state.clone()],
                            boundary_jerk: &ws.boundary_jerk[state.clone()],
                            current_velocity: &ws.current_velocity[state.clone()],
                            current_acceleration: &ws.current_acceleration[state.clone()],
                            current_knots: &ws.current_knots[knots.clone()],
                            goal,
                        },
                        scale,
                        &mut ws.band,
                        &mut ws.rhs,
                        &mut ws.candidate_knots[knots.clone()],
                    );
                }
            }
            for lane in 0..lanes {
                let start = &request.start[lane * dof..(lane + 1) * dof];
                let goal = &request.goal_position[lane * dof..(lane + 1) * dof];
                let state = lane * state_len..(lane + 1) * state_len;
                let knots = lane * knot_len..(lane + 1) * knot_len;
                operator.rollout_lane(
                    &ws.candidate_knots[knots],
                    start,
                    goal,
                    LaneDerivatives {
                        position: &mut ws.scratch_position[..],
                        velocity: &mut ws.candidate_velocity[state.clone()],
                        acceleration: &mut ws.candidate_acceleration[state.clone()],
                        jerk: &mut ws.candidate_jerk[state.clone()],
                    },
                );
                ws.candidate_dt[lane] = operator.required_dt(
                    &ws.candidate_velocity[state.clone()],
                    &ws.candidate_acceleration[state.clone()],
                    &ws.candidate_jerk[state.clone()],
                );
            }
            for lane in 0..lanes {
                if ws.candidate_dt[lane] >= ws.current_dt[lane] {
                    continue;
                }
                ws.current_dt[lane] = ws.candidate_dt[lane];
                let state = lane * state_len..(lane + 1) * state_len;
                ws.current_velocity[state.clone()]
                    .copy_from_slice(&ws.candidate_velocity[state.clone()]);
                ws.current_acceleration[state.clone()]
                    .copy_from_slice(&ws.candidate_acceleration[state.clone()]);
                ws.current_jerk[state.clone()].copy_from_slice(&ws.candidate_jerk[state.clone()]);
                let knots = lane * knot_len..(lane + 1) * knot_len;
                ws.current_knots[knots.clone()].copy_from_slice(&ws.candidate_knots[knots]);
            }
        }

        let required_dt = ws.current_dt.iter().copied().fold(0.0f32, f32::max);
        if required_dt > self.config.trajectory_dt {
            return Err(TrajectoryError::InfeasibleDt {
                required_dt,
                requested_dt: self.config.trajectory_dt,
            });
        }
        let knots = Tensor::new(&[lanes, knot_count, dof], ws.current_knots.clone())
            .map_err(TrajectoryError::shape)?;
        Ok(SeedFitOutput {
            knots,
            required_dt: ws.current_dt.clone(),
        })
    }

    fn validate_request(&self, request: &SeedFitRequest<'_>) -> Result<(), TrajectoryError> {
        let dof = self.config.dof;
        let expected = [self.config.num_lanes, self.native_horizon(), dof];
        if request.target_position.rank() != 3 {
            return Err(TrajectoryError::shape(ShapeError::Rank {
                what: "seed_fit.target_position",
                expected: 3,
                got: request.target_position.shape().to_vec(),
            }));
        }
        if request.target_position.shape() != expected {
            return Err(TrajectoryError::shape(ShapeError::Mismatch {
                what: "seed_fit.target_position",
                expected: expected.to_vec(),
                got: request.target_position.shape().to_vec(),
            }));
        }
        if !request.target_position.is_finite() {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.target_position",
                detail: "must be finite".to_owned(),
            });
        }
        let boundary_len = self.config.num_lanes * dof;
        if request.start.len() != boundary_len || request.goal_position.len() != boundary_len {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.boundary",
                detail: format!(
                    "expected {boundary_len} start and goal entries, found {} and {}",
                    request.start.len(),
                    request.goal_position.len()
                ),
            });
        }
        if request.start.iter().any(|state| {
            !state.position.is_finite()
                || !state.velocity.is_finite()
                || !state.acceleration.is_finite()
                || !state.jerk.is_finite()
        }) || request.goal_position.iter().any(|value| !value.is_finite())
        {
            return Err(TrajectoryError::InvalidValue {
                what: "seed_fit.boundary",
                detail: "start states and goals must be finite".to_owned(),
            });
        }
        Ok(())
    }
}

/// Build the sample table of one layout.
fn build_samples(config: &SeedFitConfig, native: usize) -> Vec<Sample> {
    let total_knots = config.n_knots + SUPPORT;
    let steps = config.interpolation_steps;
    let knot_dt = config.trajectory_dt.max(DT_FLOOR) * steps as f32;
    let knot_dt_2 = knot_dt * knot_dt;
    let knot_dt_3 = knot_dt * knot_dt * knot_dt;
    let free = config.n_knots - 1;
    let mut samples = Vec::with_capacity(native);
    for h in 0..native {
        let raw = h / steps;
        let (knot, coordinate) = if raw >= total_knots {
            (total_knots - 1, 1.0)
        } else {
            (raw, (h as f32 / steps as f32) - raw as f32)
        };
        let boundary = if knot < SUPPORT {
            Boundary::Start
        } else if knot > config.n_knots - 1 {
            Boundary::Goal
        } else {
            Boundary::Interior
        };
        let substitution = match boundary {
            Boundary::Start => Some(Substitution {
                first_slot: 0,
                first_fixed: knot,
                count: SUPPORT - knot,
            }),
            Boundary::Goal => {
                let count = knot - config.n_knots + 1;
                Some(Substitution {
                    first_slot: SUPPORT - count,
                    first_fixed: 0,
                    count,
                })
            }
            Boundary::Interior => None,
        };
        let basis = cubic_basis(coordinate);
        let mut controls = [None; SUPPORT];
        let first_control = knot as isize - SUPPORT as isize;
        for (slot, entry) in controls.iter_mut().enumerate() {
            let index = first_control + slot as isize;
            if index >= 0 && (index as usize) < free {
                *entry = Some(index as usize);
            }
        }
        samples.push(Sample {
            boundary,
            substitution,
            position: basis.position,
            velocity: basis.velocity.map(|value| value / knot_dt),
            acceleration: basis.acceleration.map(|value| value / knot_dt_2),
            jerk: basis.jerk.map(|value| value / knot_dt_3),
            controls,
        });
    }
    samples
}

/// Sum of squares of every position and acceleration basis entry.
fn basis_traces(samples: &[Sample]) -> (f32, f32) {
    let mut position = 0.0;
    let mut acceleration = 0.0;
    for sample in samples {
        for slot in 0..SUPPORT {
            if sample.controls[slot].is_none() {
                continue;
            }
            position += sample.position[slot] * sample.position[slot];
            acceleration += sample.acceleration[slot] * sample.acceleration[slot];
        }
    }
    (position, acceleration)
}

/// Accumulate the position normal, and optionally the weighted acceleration normal.
fn accumulate_normal(band: &mut [f32], samples: &[Sample], acceleration_weight: Option<f32>) {
    for sample in samples {
        for (row_slot, row) in sample.controls.iter().enumerate() {
            let Some(row) = *row else { continue };
            for (column_slot, column) in sample.controls.iter().enumerate() {
                let Some(column) = *column else { continue };
                if column > row || row - column >= NORMAL_BANDWIDTH {
                    continue;
                }
                let mut value = sample.position[row_slot] * sample.position[column_slot];
                if let Some(weight) = acceleration_weight {
                    value +=
                        weight * sample.acceleration[row_slot] * sample.acceleration[column_slot];
                }
                band[row * NORMAL_BANDWIDTH + row - column] += value;
            }
        }
    }
}

/// Factor a lower-band symmetric positive-definite matrix in place.
///
/// The CUDA banded factorization clamps a non-positive pivot to [`PIVOT_FLOOR`]
/// instead of failing; the port keeps that numeric policy so a degenerate
/// weighting cannot turn a fit into a panic.
fn factor_band(free: usize, band: &mut [f32]) {
    for column in 0..free {
        let mut value = band[column * NORMAL_BANDWIDTH];
        for inner in column.saturating_sub(NORMAL_BANDWIDTH - 1)..column {
            let entry = band[column * NORMAL_BANDWIDTH + column - inner];
            value -= entry * entry;
        }
        band[column * NORMAL_BANDWIDTH] = value.max(PIVOT_FLOOR).sqrt();
        for row in column + 1..(free).min(column + NORMAL_BANDWIDTH) {
            let mut value = band[row * NORMAL_BANDWIDTH + row - column];
            for inner in row.saturating_sub(NORMAL_BANDWIDTH - 1)..column {
                value -= band[row * NORMAL_BANDWIDTH + row - inner]
                    * band[column * NORMAL_BANDWIDTH + column - inner];
            }
            band[row * NORMAL_BANDWIDTH + row - column] = value / band[column * NORMAL_BANDWIDTH];
        }
    }
}

/// Solve a factored lower-band system in place for one right-hand side.
fn solve_band(free: usize, band: &[f32], rhs: &mut [f32]) {
    for row in 0..free {
        let mut value = rhs[row];
        for column in row.saturating_sub(NORMAL_BANDWIDTH - 1)..row {
            value -= band[row * NORMAL_BANDWIDTH + row - column] * rhs[column];
        }
        rhs[row] = value / band[row * NORMAL_BANDWIDTH];
    }
    for reverse in 0..free {
        let row = free - 1 - reverse;
        let mut value = rhs[row];
        for column in row + 1..(free).min(row + NORMAL_BANDWIDTH) {
            value -= band[column * NORMAL_BANDWIDTH + column - row] * rhs[column];
        }
        rhs[row] = value / band[row * NORMAL_BANDWIDTH];
    }
}

/// Dot product of one basis row and its supporting control values.
fn dot(weights: &[f32; SUPPORT], values: &[f32; SUPPORT]) -> f32 {
    let mut sum = 0.0;
    for (weight, value) in weights.iter().zip(values.iter()) {
        sum += weight * value;
    }
    sum
}

/// Multiply two lengths, reporting the field that overflowed `usize`.
fn checked_product(
    left: usize,
    right: usize,
    what: &'static str,
) -> Result<usize, TrajectoryError> {
    left.checked_mul(right)
        .ok_or_else(|| TrajectoryError::InvalidValue {
            what,
            detail: "element count overflows usize".to_owned(),
        })
}

/// Normalized progress of each native sample along the executable interval.
///
/// The first and last `steps` samples are stationary endpoint padding and the
/// interior is uniform in joint-space arc length, matching `_arc_progress` in
/// `trajectory_seed_fitter.py`.
fn arc_progress(native: usize, steps: usize) -> Result<Vec<f32>, TrajectoryError> {
    let active = native.saturating_sub(2 * steps);
    if active < 2 {
        return Err(TrajectoryError::InvalidValue {
            what: "seed_fit.arc_progress",
            detail: "the rollout horizon is too short for endpoint padding".to_owned(),
        });
    }
    let mut progress = vec![0.0f32; native];
    let last = (active - 1) as f32;
    for (index, value) in progress[steps..steps + active].iter_mut().enumerate() {
        *value = index as f32 / last;
    }
    progress[native - steps..].fill(1.0);
    Ok(progress)
}

/// Largest velocity, acceleration, and jerk ratio of one lane's native states.
///
/// Returns `max(|v| / vmax, sqrt(|a| / amax), cbrt(|j| / jmax))`, the scale
/// [`SeedFitter`] multiplies by the reference timestep. `velocity`,
/// `acceleration`, and `jerk` are `[steps * dof]` row-major states and the three
/// limit slices hold one bound per joint. This is the exact reduction of
/// `required_dt_kernel` in
/// `curobo/_src/curobolib/kernels/trajectory/seed_fitter/seed_fitter_kernel.cuh`,
/// shared with the `trajectory.seed_required_dt` kernel oracle.
///
/// # Panics
///
/// Panics when a limit slice is empty or the derivative slices disagree in
/// length; [`SeedFitter`] validates both before it calls this helper.
#[must_use]
pub fn required_timestep(
    velocity: &[f32],
    acceleration: &[f32],
    jerk: &[f32],
    max_velocity: &[f32],
    max_acceleration: &[f32],
    max_jerk: &[f32],
) -> f32 {
    let dof = max_velocity.len();
    let mut velocity_score = 0.0f32;
    let mut acceleration_score = 0.0f32;
    let mut jerk_score = 0.0f32;
    for index in 0..velocity.len() {
        let joint = index % dof;
        velocity_score = velocity_score.max((velocity[index] / max_velocity[joint]).abs());
        acceleration_score =
            acceleration_score.max((acceleration[index] / max_acceleration[joint]).abs());
        jerk_score = jerk_score.max((jerk[index] / max_jerk[joint]).abs());
    }
    velocity_score.max(acceleration_score.sqrt().max(jerk_score.cbrt()))
}

/// Resample a dense polyline onto normalized arc-length `arc_progress`.
///
/// `target` is a `[lanes, steps, dof]` dense polyline and `arc_progress` holds one
/// normalized distance per output sample. A path whose total length is below
/// `1e-8` has no arc-length parameterization: every sample then holds the first
/// path sample, which is the documented one-sample behavior of a stationary graph
/// path. This mirrors `resample_dense_kernel`.
///
/// # Errors
///
/// Returns a shape error when `target` is not `[lanes, steps, dof]`, and
/// [`TrajectoryError::TimingLength`] when `arc_progress` does not have `steps`
/// entries.
pub fn resample_by_arc_length(
    target: &Tensor,
    arc_progress: &[f32],
) -> Result<Tensor, TrajectoryError> {
    if target.rank() != 3 {
        return Err(TrajectoryError::shape(ShapeError::Rank {
            what: "seed_fit.target_path",
            expected: 3,
            got: target.shape().to_vec(),
        }));
    }
    let shape = target.shape();
    let (lanes, steps, dof) = (shape[0], shape[1], shape[2]);
    if lanes == 0 || steps == 0 || dof == 0 {
        return Err(TrajectoryError::shape(ShapeError::EmptyDimension {
            what: "seed_fit.target_path",
            shape: shape.to_vec(),
        }));
    }
    let mut data = vec![0.0f32; lanes * steps * dof];
    resample_by_arc_length_into(target.data(), arc_progress, lanes, steps, dof, &mut data)?;
    Tensor::new(shape, data).map_err(TrajectoryError::shape)
}

/// Resample into a caller buffer, the form the fitter's workspace uses.
fn resample_by_arc_length_into(
    target: &[f32],
    arc_progress: &[f32],
    lanes: usize,
    steps: usize,
    dof: usize,
    out: &mut [f32],
) -> Result<(), TrajectoryError> {
    if arc_progress.len() != steps {
        return Err(TrajectoryError::TimingLength {
            what: "seed_fit.arc_progress",
            expected: steps,
            got: arc_progress.len(),
        });
    }
    if steps < 2 {
        return Err(TrajectoryError::InvalidValue {
            what: "seed_fit.target_path",
            detail: "arc-length resampling needs at least two path samples".to_owned(),
        });
    }
    let mut lengths = vec![0.0f32; steps - 1];
    let mut cumulative = vec![0.0f32; steps];
    for lane in 0..lanes {
        let path = &target[lane * steps * dof..(lane + 1) * steps * dof];
        for (segment, length) in lengths.iter_mut().enumerate() {
            let mut squared = 0.0f32;
            for joint in 0..dof {
                let delta = path[(segment + 1) * dof + joint] - path[segment * dof + joint];
                squared += delta * delta;
            }
            *length = squared.sqrt();
        }
        for segment in 0..steps - 1 {
            cumulative[segment + 1] = cumulative[segment] + lengths[segment];
        }
        let total = cumulative[steps - 1];
        let output = &mut out[lane * steps * dof..(lane + 1) * steps * dof];
        for (sample, progress) in arc_progress.iter().enumerate() {
            let query = progress * total;
            let mut low = 0;
            let mut high = steps - 2;
            while low < high {
                let mid = (low + high) / 2;
                if query <= cumulative[mid + 1] {
                    high = mid;
                } else {
                    low = mid + 1;
                }
            }
            let mut alpha = 0.0f32;
            if total > DEGENERATE_LENGTH && lengths[low] > DEGENERATE_LENGTH {
                alpha = ((query - cumulative[low]) / lengths[low]).clamp(0.0, 1.0);
            }
            for joint in 0..dof {
                let start = path[low * dof + joint];
                let end = path[(low + 1) * dof + joint];
                output[sample * dof + joint] = start + alpha * (end - start);
            }
        }
    }
    Ok(())
}
