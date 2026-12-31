// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host-owned facade for fixed-path time optimization.
//!
//! [`TrajectoryTimeOpt`] owns one [`TimeOptSolver`] layout and last solved
//! path. [`TrajectoryTimeOpt::timeopt`] validates a fixed-path request, runs
//! [`TimeOptSolver::retime`] on the CPU reference path, and returns a
//! [`TimeOptResult`] with the optimized timing table, sampled states, status
//! masks, and uniform-speed reference duration. [`TrajectoryTimeOpt::sample`]
//! interpolates the last successful solve at requested physical times through
//! the same clamped cubic speed law.
//!
//! A path that cannot satisfy its limits at any speed is reported as a
//! [`TimeOptResult`] with `success = false` and a nonzero status, never as a
//! fabricated success. Malformed shapes, values, and model contracts return
//! [`TrajectoryError`] values. No CUDA graph is captured or replayed here and
//! no GPU kernel is launched.

use curobo_kinematics::Dynamics;
use curobo_types::{JointState, Tensor};

use crate::basis::{CUBIC_SUPPORT, cubic_basis};
use crate::boundary::{BoundaryState, start_support};
use crate::error::TrajectoryError;
use crate::spline::span_coordinate;
use crate::timeopt::{TimeOptConfig, TimeOptLimits, TimeOptRequest, TimeOptSolver};
use crate::timing::{SPEED_CONTROLS, TimingBasis, physical_derivatives};

/// Status of a feasible optimization.
pub const STATUS_FEASIBLE: i32 = 0;
/// Status of a path that has no feasible uniform-speed initializer.
pub const STATUS_NO_FEASIBLE_INITIALIZER: i32 = 1;
/// Status of a path whose final sampled validation failed.
pub const STATUS_OUTPUT_VALIDATION_FAILED: i32 = 2;

/// Result of one [`TrajectoryTimeOpt::timeopt`] request.
///
/// All samples use the uniform output grid of `num_intervals + 1` nodes over
/// `[0, 1]`. `success` denotes sampled feasibility of every lane, matching the
/// Python result contract; continuous-time feasibility is not certified.
#[derive(Clone, Debug)]
pub struct TimeOptResult {
    timing_controls: Tensor,
    path_parameter: Tensor,
    time: Tensor,
    position: Tensor,
    velocity: Tensor,
    acceleration: Tensor,
    jerk: Tensor,
    torque: Option<Tensor>,
    success: Vec<bool>,
    status: Vec<i32>,
    optimization_ok: Vec<bool>,
    uniform_duration: Vec<f32>,
    stationary: Vec<bool>,
}

impl TimeOptResult {
    /// Physical squared-speed controls `[B, 32]` of the returned time law.
    #[must_use]
    pub const fn timing_controls(&self) -> &Tensor {
        &self.timing_controls
    }

    /// Common uniform path-coordinate output grid `[G]`.
    #[must_use]
    pub const fn path_parameter(&self) -> &Tensor {
        &self.path_parameter
    }

    /// Integrated times `[B, G]`, starting at zero.
    #[must_use]
    pub const fn time(&self) -> &Tensor {
        &self.time
    }

    /// Positions `[B, G, D]` on the uniform output grid.
    #[must_use]
    pub const fn position(&self) -> &Tensor {
        &self.position
    }

    /// Velocities `[B, G, D]`.
    #[must_use]
    pub const fn velocity(&self) -> &Tensor {
        &self.velocity
    }

    /// Accelerations `[B, G, D]`.
    #[must_use]
    pub const fn acceleration(&self) -> &Tensor {
        &self.acceleration
    }

    /// Jerks `[B, G, D]`.
    #[must_use]
    pub const fn jerk(&self) -> &Tensor {
        &self.jerk
    }

    /// Rigid-body torques `[B, G, D]`, or `None` when inverse dynamics is disabled.
    #[must_use]
    pub const fn torque(&self) -> Option<&Tensor> {
        self.torque.as_ref()
    }

    /// Sampled feasibility of every lane `[B]`.
    #[must_use]
    pub fn success(&self) -> &[bool] {
        &self.success
    }

    /// Per-lane status codes `[B]`.
    #[must_use]
    pub fn status(&self) -> &[i32] {
        &self.status
    }

    /// Whether every attempted Newton system was numerically valid `[B]`.
    #[must_use]
    pub fn optimization_ok(&self) -> &[bool] {
        &self.optimization_ok
    }

    /// Constant-speed seed duration `[B]` in seconds.
    #[must_use]
    pub fn uniform_duration(&self) -> &[f32] {
        &self.uniform_duration
    }

    /// Exact stationary-geometry flags `[B]`.
    #[must_use]
    pub fn stationary(&self) -> &[bool] {
        &self.stationary
    }

    /// Integrated final time `[B]` in seconds.
    #[must_use]
    pub fn duration(&self) -> Vec<f32> {
        let nodes = self.time.shape()[1];
        self.time
            .data()
            .chunks_exact(nodes)
            .map(|lane| lane[nodes - 1])
            .collect()
    }
}

/// Interpolated joint states at requested physical times.
///
/// Every field has shape `[B, N, D]` for requested times `[B, N]`.
#[derive(Clone, Debug)]
pub struct TimeOptSamples {
    position: Tensor,
    velocity: Tensor,
    acceleration: Tensor,
    jerk: Tensor,
}

impl TimeOptSamples {
    /// Positions `[B, N, D]`.
    #[must_use]
    pub const fn position(&self) -> &Tensor {
        &self.position
    }

    /// Velocities `[B, N, D]`.
    #[must_use]
    pub const fn velocity(&self) -> &Tensor {
        &self.velocity
    }

    /// Accelerations `[B, N, D]`.
    #[must_use]
    pub const fn acceleration(&self) -> &Tensor {
        &self.acceleration
    }

    /// Jerks `[B, N, D]`.
    #[must_use]
    pub const fn jerk(&self) -> &Tensor {
        &self.jerk
    }
}

/// Last successful solve retained for [`TrajectoryTimeOpt::sample`].
#[derive(Clone, Debug)]
struct SolvedPath {
    polygon: Vec<f32>,
    polygon_count: usize,
    spans: usize,
    timing: Tensor,
    time: Tensor,
}

/// Fixed-path time optimizer with a retained last result for sampling.
///
/// Construction validates the layout and limits and builds the static
/// [`TimeOptSolver`] tables once. Requests reuse the instance; only a change
/// between static and reference timing rebuilds the solver tables, matching the
/// Python `_setup_path` contract. A failed request clears the retained result
/// so `sample` cannot expose stale states.
#[derive(Debug)]
pub struct TrajectoryTimeOpt {
    config: TimeOptConfig,
    limits: TimeOptLimits,
    dynamics: Dynamics,
    enable_inverse_dynamics: bool,
    solver: Option<TimeOptSolver>,
    last: Option<SolvedPath>,
}

impl TrajectoryTimeOpt {
    /// Build one facade from a validated layout, limits, and dynamics model.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] when the limits have the wrong
    /// width for the configuration or the model has another joint count, and
    /// the [`TimeOptConfig`] and [`TimeOptSolver::new`] validation errors.
    pub fn new(
        config: TimeOptConfig,
        limits: TimeOptLimits,
        dynamics: Dynamics,
        enable_inverse_dynamics: bool,
    ) -> Result<Self, TrajectoryError> {
        let config = config.with_reference(config.reference)?;
        if limits.velocity().len() != config.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.limits",
                detail: format!(
                    "expected one velocity limit per joint, found {} for {} joints",
                    limits.velocity().len(),
                    config.dof
                ),
            });
        }
        if dynamics.dof() != config.dof {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.dynamics",
                detail: format!(
                    "expected a {} joint model, got {} joints",
                    config.dof,
                    dynamics.dof()
                ),
            });
        }
        let solver_limits = if enable_inverse_dynamics {
            limits.clone()
        } else {
            // Inverse dynamics disabled: keep the effort family nonbinding while
            // still computing the same linear rows on the CPU reference path.
            let dof = limits.velocity().len();
            let wide = vec![1.0e6f32; dof];
            let narrow = vec![-1.0e6f32; dof];
            TimeOptLimits::new(
                limits.velocity(),
                limits.acceleration(),
                limits.jerk(),
                &narrow,
                &wide,
            )?
        };
        let solver = TimeOptSolver::new(config, solver_limits.clone())?;
        Ok(Self {
            config,
            limits: solver_limits,
            dynamics,
            enable_inverse_dynamics,
            solver: Some(solver),
            last: None,
        })
    }

    /// Base configuration of the layout.
    #[must_use]
    pub const fn config(&self) -> &TimeOptConfig {
        &self.config
    }

    /// Unscaled limits this facade enforces (before solver limit scales).
    #[must_use]
    pub const fn limits(&self) -> &TimeOptLimits {
        &self.limits
    }

    /// Rigid-body dynamics model used for effort coefficients.
    #[must_use]
    pub const fn dynamics(&self) -> &Dynamics {
        &self.dynamics
    }

    /// Whether inverse dynamics is enabled for returned torques.
    #[must_use]
    pub const fn enable_inverse_dynamics(&self) -> bool {
        self.enable_inverse_dynamics
    }

    /// Retime one fixed path and return its optimized timing and states.
    ///
    /// `controls` is `[B, K, D]`, `start` and `goal` are lane-major `[B * D]`,
    /// `start_state` optionally carries the `[B * D]` start boundary states
    /// required by reference timing, and `knot_dt` is the optional `[B]`
    /// reference knot interval that selects reference timing.
    ///
    /// Infeasible paths return `Ok` with `success = false` and a nonzero
    /// status. Malformed inputs and contract violations return `Err`.
    ///
    /// # Errors
    ///
    /// Returns the shape, finiteness, and timing contract errors of the
    /// request, and the [`TimeOptSolver::new`] errors when a reference-timing
    /// solver layout cannot be built.
    pub fn timeopt(
        &mut self,
        controls: &Tensor,
        start: &[f32],
        goal: &[f32],
        start_state: Option<&[BoundaryState]>,
        knot_dt: Option<&[f32]>,
    ) -> Result<TimeOptResult, TrajectoryError> {
        self.last = None;
        self.validate_request_shapes(controls, start, goal, start_state, knot_dt)?;
        let batch = self.config.num_lanes;
        let dof = self.config.dof;
        let knots = self.config.n_knots;
        let reference = knot_dt.is_some();
        if self
            .solver
            .as_ref()
            .is_none_or(|solver| solver.config().reference != reference)
        {
            let config = self.config.with_reference(reference)?;
            self.solver = Some(TimeOptSolver::new(config, self.limits.clone())?);
        }
        let boundary = build_boundary(start, start_state, batch, dof);
        let stationary = (0..batch)
            .map(|lane| lane_stationary(lane, controls, start, goal, &boundary, knot_dt))
            .collect::<Vec<_>>();
        let outcome = {
            let solver = self
                .solver
                .as_ref()
                .expect("the solver layout was built before solving");
            let request = TimeOptRequest {
                controls,
                start,
                goal,
                start_state: Some(&boundary),
                knot_dt,
                dynamics: &self.dynamics,
            };
            solver.retime(&request)
        };
        match outcome {
            Ok(output) => {
                let (uniform_duration, polygon, polygon_count, spans) = {
                    let solver = self
                        .solver
                        .as_ref()
                        .expect("the solver layout was built before solving");
                    let polygon = build_polygon(controls, goal, &boundary, knot_dt, reference);
                    let polygon_count = polygon_control_count(knots, reference);
                    let spans = polygon_count - 3;
                    let uniform = uniform_durations(&polygon, solver, &self.dynamics, batch, dof)?;
                    (uniform, polygon, polygon_count, spans)
                };
                let nodes = self.config.num_intervals + 1;
                let path_parameter = Tensor::new(
                    &[nodes],
                    (0..nodes)
                        .map(|index| index as f32 / self.config.num_intervals as f32)
                        .collect(),
                )
                .map_err(TrajectoryError::shape)?;
                let timing = output.timing().clone();
                let time = output.time().clone();
                let result = TimeOptResult {
                    timing_controls: timing.clone(),
                    path_parameter,
                    time: time.clone(),
                    position: output.position().clone(),
                    velocity: output.velocity().clone(),
                    acceleration: output.acceleration().clone(),
                    jerk: output.jerk().clone(),
                    torque: self
                        .enable_inverse_dynamics
                        .then(|| output.torque().clone()),
                    success: vec![true; batch],
                    status: vec![STATUS_FEASIBLE; batch],
                    optimization_ok: vec![true; batch],
                    uniform_duration,
                    stationary,
                };
                self.last = Some(SolvedPath {
                    polygon,
                    polygon_count,
                    spans,
                    timing,
                    time,
                });
                Ok(result)
            }
            Err(error) => self.infeasible_result(error, batch, &stationary),
        }
    }

    /// Interpolate the last successful solve at requested physical times.
    ///
    /// `times` has shape `[B, N]` with `N > 0`; values outside the horizon hold
    /// the endpoint states, matching [`TimingBasis::progress_at_time`]. The
    /// returned states have shape `[B, N, D]`.
    ///
    /// # Errors
    ///
    /// Returns [`TrajectoryError::InvalidValue`] when no successful solve is
    /// retained, when `times` is not a `[B, N]` tensor with positive `N`, or
    /// when a requested time is non-finite, and the time-table errors of
    /// [`TimingBasis::progress_at_time`].
    pub fn sample(&self, times: &Tensor) -> Result<TimeOptSamples, TrajectoryError> {
        let last = self
            .last
            .as_ref()
            .ok_or_else(|| TrajectoryError::InvalidValue {
                what: "time_opt.sample",
                detail: "call timeopt before requesting sample states".to_owned(),
            })?;
        let batch = self.config.num_lanes;
        let dof = self.config.dof;
        if times.rank() != 2 {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.times",
                detail: format!(
                    "expected a [B, N] tensor with N > 0, got shape {:?}",
                    times.shape()
                ),
            });
        }
        let shape = times.shape();
        if shape[0] != batch || shape[1] == 0 {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.times",
                detail: format!("expected shape [{batch}, N] with N > 0, got {shape:?}"),
            });
        }
        if times.data().iter().any(|value| !value.is_finite()) {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.times",
                detail: "requested times must be finite".to_owned(),
            });
        }
        let count = shape[1];
        let nodes = last.time.shape()[1];
        let basis = TimingBasis::new();
        let spans = last.spans as f32;
        let mut position = vec![0.0f32; batch * count * dof];
        let mut velocity = vec![0.0f32; batch * count * dof];
        let mut acceleration = vec![0.0f32; batch * count * dof];
        let mut jerk = vec![0.0f32; batch * count * dof];
        for lane in 0..batch {
            let time_row = &last.time.data()[lane * nodes..(lane + 1) * nodes];
            let timing_row =
                &last.timing.data()[lane * SPEED_CONTROLS..(lane + 1) * SPEED_CONTROLS];
            for sample in 0..count {
                let seconds = times.data()[lane * count + sample];
                let rate = basis.progress_at_time(time_row, timing_row, seconds)?;
                let coordinate = span_coordinate(rate.progress, last.spans);
                let local = cubic_basis(coordinate.local);
                for joint in 0..dof {
                    let mut support = [0.0f32; CUBIC_SUPPORT];
                    for (slot, value) in support.iter_mut().enumerate() {
                        *value =
                            last.polygon[((lane * last.polygon_count + coordinate.segment + slot)
                                * dof)
                                + joint];
                    }
                    let anchor = support[0];
                    let mut centered = support;
                    for value in &mut centered {
                        *value -= anchor;
                    }
                    let normalized = [
                        dot(&local.position, &support),
                        dot(&local.velocity, &centered) * spans,
                        dot(&local.acceleration, &centered) * spans * spans,
                        dot(&local.jerk, &centered) * spans * spans * spans,
                    ];
                    let physical = physical_derivatives(&normalized, &rate);
                    let index = (lane * count + sample) * dof + joint;
                    position[index] = physical[0];
                    velocity[index] = physical[1];
                    acceleration[index] = physical[2];
                    jerk[index] = physical[3];
                }
            }
        }
        let shape = [batch, count, dof];
        Ok(TimeOptSamples {
            position: Tensor::new(&shape, position).map_err(TrajectoryError::shape)?,
            velocity: Tensor::new(&shape, velocity).map_err(TrajectoryError::shape)?,
            acceleration: Tensor::new(&shape, acceleration).map_err(TrajectoryError::shape)?,
            jerk: Tensor::new(&shape, jerk).map_err(TrajectoryError::shape)?,
        })
    }

    /// Require a request whose layout this facade can evaluate.
    fn validate_request_shapes(
        &self,
        controls: &Tensor,
        start: &[f32],
        goal: &[f32],
        start_state: Option<&[BoundaryState]>,
        knot_dt: Option<&[f32]>,
    ) -> Result<(), TrajectoryError> {
        let batch = self.config.num_lanes;
        let dof = self.config.dof;
        let expected = [batch, self.config.n_knots, dof];
        if controls.shape() != expected {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.controls",
                detail: format!("expected shape {expected:?}, got {:?}", controls.shape()),
            });
        }
        let boundary = batch * dof;
        if start.len() != boundary || goal.len() != boundary {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.boundary",
                detail: format!(
                    "expected {boundary} start and goal values, found {} and {}",
                    start.len(),
                    goal.len()
                ),
            });
        }
        if let Some(states) = start_state
            && states.len() != boundary
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.start_state",
                detail: format!("expected {boundary} start states, found {}", states.len()),
            });
        }
        if let Some(dt) = knot_dt
            && dt.len() != batch
        {
            return Err(TrajectoryError::InvalidValue {
                what: "time_opt.knot_dt",
                detail: format!("expected {batch} reference intervals, found {}", dt.len()),
            });
        }
        Ok(())
    }

    /// Map an infeasible solve to a failure result and every other error out.
    fn infeasible_result(
        &self,
        error: TrajectoryError,
        batch: usize,
        stationary: &[bool],
    ) -> Result<TimeOptResult, TrajectoryError> {
        let status = match &error {
            TrajectoryError::Infeasible { what, .. } if *what == "numerical" => {
                STATUS_OUTPUT_VALIDATION_FAILED
            }
            TrajectoryError::Infeasible { .. } | TrajectoryError::TorqueInfeasible { .. } => {
                STATUS_NO_FEASIBLE_INITIALIZER
            }
            _ => return Err(error),
        };
        let dof = self.config.dof;
        let nodes = self.config.num_intervals + 1;
        let empty = |shape: &[usize]| -> Result<Tensor, TrajectoryError> {
            Tensor::zeros(shape).map_err(TrajectoryError::shape)
        };
        let torque = if self.enable_inverse_dynamics {
            Some(empty(&[batch, nodes, dof])?)
        } else {
            None
        };
        Ok(TimeOptResult {
            timing_controls: empty(&[batch, SPEED_CONTROLS])?,
            path_parameter: Tensor::new(
                &[nodes],
                (0..nodes)
                    .map(|index| index as f32 / self.config.num_intervals as f32)
                    .collect(),
            )
            .map_err(TrajectoryError::shape)?,
            time: empty(&[batch, nodes])?,
            position: empty(&[batch, nodes, dof])?,
            velocity: empty(&[batch, nodes, dof])?,
            acceleration: empty(&[batch, nodes, dof])?,
            jerk: empty(&[batch, nodes, dof])?,
            torque,
            success: vec![false; batch],
            status: vec![status; batch],
            optimization_ok: vec![false; batch],
            uniform_duration: vec![0.0; batch],
            stationary: stationary.to_vec(),
        })
    }
}

fn build_boundary(
    start: &[f32],
    start_state: Option<&[BoundaryState]>,
    batch: usize,
    dof: usize,
) -> Vec<BoundaryState> {
    (0..batch * dof)
        .map(|index| match start_state {
            Some(states) => states[index],
            None => BoundaryState {
                position: start[index],
                ..BoundaryState::default()
            },
        })
        .collect()
}

fn lane_stationary(
    lane: usize,
    controls: &Tensor,
    start: &[f32],
    goal: &[f32],
    boundary: &[BoundaryState],
    knot_dt: Option<&[f32]>,
) -> bool {
    let knots = controls.shape()[1];
    let dof = controls.shape()[2];
    let dt = knot_dt.map_or(0.0, |values| values[lane]);
    for joint in 0..dof {
        let position = start[lane * dof + joint];
        if goal[lane * dof + joint] != position {
            return false;
        }
        let support = start_support(boundary[lane * dof + joint], dt);
        if support.iter().any(|value| *value != position) {
            return false;
        }
        for control in 0..knots {
            if controls.data()[(lane * knots + control) * dof + joint] != position {
                return false;
            }
        }
    }
    true
}

fn polygon_control_count(knots: usize, reference: bool) -> usize {
    knots + if reference { 6 } else { 5 }
}

/// Materialize the exact polygon the solver samples: three start supports plus
/// the first `K - 1` action controls for static timing, all four supports for
/// reference timing, and three goal controls in both cases.
fn build_polygon(
    controls: &Tensor,
    goal: &[f32],
    boundary: &[BoundaryState],
    knot_dt: Option<&[f32]>,
    reference: bool,
) -> Vec<f32> {
    let batch = controls.shape()[0];
    let knots = controls.shape()[1];
    let dof = controls.shape()[2];
    let start_count = if reference { CUBIC_SUPPORT } else { 3 };
    let count = polygon_control_count(knots, reference);
    let mut polygon = vec![0.0f32; batch * count * dof];
    for lane in 0..batch {
        let dt = knot_dt.map_or(0.0, |values| values[lane]);
        for joint in 0..dof {
            let support = start_support(boundary[lane * dof + joint], dt);
            let base = lane * count * dof;
            if reference {
                for slot in 0..CUBIC_SUPPORT {
                    polygon[base + slot * dof + joint] = support[slot];
                }
            } else {
                for slot in 0..3 {
                    polygon[base + slot * dof + joint] = support[slot + 1];
                }
            }
            for action in 0..(knots - 1) {
                polygon[base + (start_count + action) * dof + joint] =
                    controls.data()[(lane * knots + action) * dof + joint];
            }
            let goal_value = goal[lane * dof + joint];
            for goal_slot in 0..3 {
                polygon[base + (start_count + knots - 1 + goal_slot) * dof + joint] = goal_value;
            }
        }
    }
    polygon
}

/// Constant-speed reference duration per lane under all configured limits.
fn uniform_durations(
    polygon: &[f32],
    solver: &TimeOptSolver,
    dynamics: &Dynamics,
    batch: usize,
    dof: usize,
) -> Result<Vec<f32>, TrajectoryError> {
    let tables = solver.tables();
    let limits = solver.limits();
    let spans = tables.spans();
    let count = polygon.len() / (batch * dof);
    let spans_f = spans as f32;
    let intervals = tables.intervals();
    let nodes = intervals + 1;
    let samples = batch * nodes * dof;
    let mut positions = vec![0.0f32; samples];
    let mut slopes = vec![0.0f32; samples];
    let mut curvatures = vec![0.0f32; samples];
    for lane in 0..batch {
        for node in 0..nodes {
            let progress = node as f32 / intervals as f32;
            let coordinate = span_coordinate(progress, spans);
            let basis = cubic_basis(coordinate.local);
            for joint in 0..dof {
                let mut support = [0.0f32; CUBIC_SUPPORT];
                for (slot, value) in support.iter_mut().enumerate() {
                    *value = polygon[((lane * count + coordinate.segment + slot) * dof) + joint];
                }
                let anchor = support[0];
                let mut centered = support;
                for value in &mut centered {
                    *value -= anchor;
                }
                let index = (lane * nodes + node) * dof + joint;
                positions[index] = dot(&basis.position, &support);
                slopes[index] = dot(&basis.velocity, &centered) * spans_f;
                curvatures[index] = dot(&basis.acceleration, &centered) * spans_f * spans_f;
            }
        }
    }
    let zeros = vec![0.0f32; samples];
    let gravity = inverse_dynamics(dynamics, &positions, &zeros, &zeros, batch, nodes, dof)?;
    let moving = inverse_dynamics(
        dynamics,
        &positions,
        &slopes,
        &curvatures,
        batch,
        nodes,
        dof,
    )?;
    let mut durations = Vec::with_capacity(batch);
    for lane in 0..batch {
        let mut kinematic_high = f32::INFINITY;
        let mut torque_low = 0.0f32;
        let mut torque_high = f32::INFINITY;
        let mut torque_feasible = true;
        let mut has_motion = false;
        for &progress in tables.grid() {
            let coordinate = span_coordinate(progress, spans);
            let basis = cubic_basis(coordinate.local);
            for joint in 0..dof {
                let mut support = [0.0f32; CUBIC_SUPPORT];
                for (slot, value) in support.iter_mut().enumerate() {
                    *value = polygon[((lane * count + coordinate.segment + slot) * dof) + joint];
                }
                let anchor = support[0];
                let mut centered = support;
                for value in &mut centered {
                    *value -= anchor;
                }
                let velocity = dot(&basis.velocity, &centered) * spans_f;
                let acceleration = dot(&basis.acceleration, &centered) * spans_f * spans_f;
                let jerk = dot(&basis.jerk, &centered) * spans_f * spans_f * spans_f;
                if velocity != 0.0 || acceleration != 0.0 || jerk != 0.0 {
                    has_motion = true;
                }
                if velocity != 0.0 {
                    let ratio = limits.velocity()[joint] / velocity.abs();
                    kinematic_high = kinematic_high.min(ratio * ratio);
                }
                if acceleration != 0.0 {
                    kinematic_high =
                        kinematic_high.min(limits.acceleration()[joint] / acceleration.abs());
                }
                if jerk != 0.0 {
                    let ratio = limits.jerk()[joint] / jerk.abs();
                    kinematic_high = kinematic_high.min(ratio.powf(2.0 / 3.0));
                }
            }
        }
        for node in 0..nodes {
            for joint in 0..dof {
                let index = (lane * nodes + node) * dof + joint;
                let gravity_value = gravity[index];
                let speed_coefficient = moving[index] - gravity_value;
                let lower = limits.effort_lower()[joint];
                let upper = limits.effort_upper()[joint];
                if speed_coefficient > 0.0 {
                    torque_low = torque_low.max((lower - gravity_value) / speed_coefficient);
                    torque_high = torque_high.min((upper - gravity_value) / speed_coefficient);
                } else if speed_coefficient < 0.0 {
                    torque_low = torque_low.max((upper - gravity_value) / speed_coefficient);
                    torque_high = torque_high.min((lower - gravity_value) / speed_coefficient);
                } else if gravity_value < lower || gravity_value > upper {
                    torque_feasible = false;
                }
            }
        }
        let high = kinematic_high.min(torque_high);
        let low = torque_low.max(0.0);
        let base = 0.5 * (high + low);
        durations.push(
            if has_motion && torque_feasible && high.is_finite() && high > low && base > 0.0 {
                base.sqrt().recip()
            } else {
                0.0
            },
        );
    }
    Ok(durations)
}

fn inverse_dynamics(
    dynamics: &Dynamics,
    position: &[f32],
    velocity: &[f32],
    acceleration: &[f32],
    batch: usize,
    nodes: usize,
    dof: usize,
) -> Result<Vec<f32>, TrajectoryError> {
    let shape = [1, batch * nodes, dof];
    let tensor =
        |values: &[f32]| Tensor::new(&shape, values.to_vec()).map_err(TrajectoryError::shape);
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

fn dot(weights: &[f32; CUBIC_SUPPORT], values: &[f32; CUBIC_SUPPORT]) -> f32 {
    let mut sum = 0.0;
    for (weight, value) in weights.iter().zip(values.iter()) {
        sum += weight * value;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use curobo_model::{KinematicsModel, RobotCfg, UrdfModel};

    const ARM_URDF: &str = r#"<robot name="one_dof">
  <link name="base">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
  <link name="tip">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="tip"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.0" upper="3.0" velocity="2.0" effort="50.0"/>
  </joint>
</robot>"#;

    const ARM_YAML: &str = r#"robot_cfg:
  kinematics:
    base_link: base
    tool_frames:
    - tip
    cspace:
      joint_names:
      - j1
    urdf_path: arm.urdf
"#;

    fn dynamics() -> Dynamics {
        let robot = RobotCfg::parse(ARM_YAML, "arm.yml").expect("test robot YAML parses");
        let urdf = UrdfModel::parse(ARM_URDF, "arm.urdf").expect("test URDF parses");
        let model =
            KinematicsModel::from_config(&robot.kinematics, &urdf).expect("test model builds");
        Dynamics::new(model).expect("test model has inertials")
    }

    fn config() -> TimeOptConfig {
        let mut config = TimeOptConfig::new(4, 1, 1).expect("valid layout");
        config.num_intervals = 32;
        config.max_iterations = 32;
        config
    }

    fn limits() -> TimeOptLimits {
        TimeOptLimits::new(&[1.0], &[4.0], &[20.0], &[-50.0], &[50.0]).expect("valid limits")
    }

    fn controls() -> Tensor {
        Tensor::new(&[1, 4, 1], vec![0.0, 0.1, 0.3, 0.5]).expect("controls shape")
    }

    #[test]
    fn timeopt_retimes_and_samples_rest_to_rest_path() {
        let mut facade =
            TrajectoryTimeOpt::new(config(), limits(), dynamics(), true).expect("facade builds");
        let result = facade
            .timeopt(&controls(), &[0.0], &[0.5], None, None)
            .expect("feasible path retimes");
        assert_eq!(result.success(), &[true]);
        assert_eq!(result.status(), &[STATUS_FEASIBLE]);
        assert_eq!(result.optimization_ok(), &[true]);
        assert_eq!(result.stationary(), &[false]);
        let duration = result.duration();
        assert!(duration[0].is_finite() && duration[0] > 0.0);
        assert!(result.timing_controls().is_finite());
        assert!(result.time().is_finite());
        assert_eq!(result.time().shape(), &[1, 33]);
        assert!(result.torque().is_some());
        assert!(result.uniform_duration()[0] >= duration[0]);

        let times =
            Tensor::new(&[1, 3], vec![0.0, duration[0] * 0.5, duration[0]]).expect("times shape");
        let samples = facade.sample(&times).expect("sample after solve");
        assert_eq!(samples.position().shape(), &[1, 3, 1]);
        assert!((samples.position().data()[0] - 0.0).abs() < 1.0e-5);
        assert!((samples.position().data()[2] - 0.5).abs() < 1.0e-4);
        assert!(samples.velocity().is_finite());
        assert!(samples.acceleration().is_finite());
        assert!(samples.jerk().is_finite());
    }

    #[test]
    fn infeasible_effort_returns_failure_without_fabricated_success() {
        let tight =
            TimeOptLimits::new(&[1.0], &[4.0], &[20.0], &[-0.001], &[0.001]).expect("tight limits");
        let mut facade =
            TrajectoryTimeOpt::new(config(), tight, dynamics(), true).expect("facade builds");
        let result = facade
            .timeopt(&controls(), &[0.0], &[0.5], None, None)
            .expect("infeasible effort returns a failure result");
        assert_eq!(result.success(), &[false]);
        assert_eq!(result.status(), &[STATUS_NO_FEASIBLE_INITIALIZER]);
        assert_eq!(result.optimization_ok(), &[false]);
        assert_eq!(result.duration(), vec![0.0]);
        assert!(result.timing_controls().is_finite());
        let times = Tensor::new(&[1, 2], vec![0.0, 0.1]).expect("times shape");
        assert!(matches!(
            facade.sample(&times),
            Err(TrajectoryError::InvalidValue { .. })
        ));
    }

    #[test]
    fn inverse_dynamics_disabled_returns_no_torque() {
        let mut facade =
            TrajectoryTimeOpt::new(config(), limits(), dynamics(), false).expect("facade builds");
        let result = facade
            .timeopt(&controls(), &[0.0], &[0.5], None, None)
            .expect("path retimes without returned torque");
        assert_eq!(result.success(), &[true]);
        assert!(result.torque().is_none());
    }
}
