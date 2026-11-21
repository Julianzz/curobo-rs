// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit endpoint support of a complete cubic control polygon.

use crate::basis::{CUBIC_DEGREE, CUBIC_SUPPORT};
use crate::error::TrajectoryError;
use crate::layout::validate_control_count;
use curobo_types::{ShapeError, Tensor};

/// Control points one cubic endpoint contributes to the complete polygon.
pub const BOUNDARY_SUPPORT: usize = CUBIC_SUPPORT;

/// Velocity weights of the four boundary controls.
const VELOCITY_WEIGHTS: [f32; BOUNDARY_SUPPORT] = [-1.0, 0.0, 1.0, 2.0];
/// Acceleration weights of the four boundary controls.
const ACCELERATION_WEIGHTS: [f32; BOUNDARY_SUPPORT] =
    [1.0 / 3.0, -1.0 / 6.0, 1.0 / 3.0, 11.0 / 6.0];
/// Jerk weights of the four boundary controls.
const JERK_WEIGHTS: [f32; BOUNDARY_SUPPORT] = [0.0, 0.0, 0.0, 1.0];

/// One coordinate's position, velocity, acceleration, and jerk at an endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundaryState {
    /// Position at the endpoint.
    pub position: f32,
    /// Velocity in units per second.
    pub velocity: f32,
    /// Acceleration in units per second squared.
    pub acceleration: f32,
    /// Jerk in units per second cubed.
    pub jerk: f32,
}

/// Four controls that place `state` at progress zero.
///
/// Mirrors `_boundary(..., 0, dt)` in
/// `curobo/_src/trajectory/trajectory_spline_export.py` and
/// `compute_fixed_knots<3>` in the CUDA boundary-constraint header.
#[must_use]
pub fn start_support(state: BoundaryState, knot_dt: f32) -> [f32; BOUNDARY_SUPPORT] {
    let velocity = state.velocity * knot_dt;
    let acceleration = state.acceleration * knot_dt * knot_dt;
    let jerk = state.jerk * knot_dt * knot_dt * knot_dt;
    let mut support = [0.0; BOUNDARY_SUPPORT];
    for (index, slot) in support.iter_mut().enumerate() {
        *slot = state.position
            + VELOCITY_WEIGHTS[index] * velocity
            + ACCELERATION_WEIGHTS[index] * acceleration
            + JERK_WEIGHTS[index] * jerk;
    }
    support
}

/// Four controls that place `state` at progress one.
///
/// Mirrors `_boundary(..., -1, dt)`: the endpoint derivatives are negated and
/// the four controls are reversed, so the stated velocity and jerk are reached
/// moving forward.
#[must_use]
pub fn goal_support(state: BoundaryState, knot_dt: f32) -> [f32; BOUNDARY_SUPPORT] {
    let velocity = -state.velocity * knot_dt;
    let acceleration = state.acceleration * knot_dt * knot_dt;
    let jerk = -state.jerk * knot_dt * knot_dt * knot_dt;
    let mut support = [0.0; BOUNDARY_SUPPORT];
    for (index, slot) in support.iter_mut().enumerate() {
        let reversed = BOUNDARY_SUPPORT - 1 - index;
        *slot = state.position
            + VELOCITY_WEIGHTS[reversed] * velocity
            + ACCELERATION_WEIGHTS[reversed] * acceleration
            + JERK_WEIGHTS[reversed] * jerk;
    }
    support
}

/// Materialize `[B, C, D]` complete controls from `[B, K, D]` action controls.
///
/// `C = K + 2 * degree + 1` for the cubic case: four start supports, the first
/// `K - 1` action controls, then four goal supports, exactly as
/// `native_spline` builds them. `start` and `goal` are lane-major `[B * D]`
/// endpoint states, and `knot_dt` holds one positive interval per lane.
///
/// # Errors
///
/// Returns a shape error for a non-`[B, K, D]` or empty layout,
/// [`TrajectoryError::InvalidControlCount`] when the complete polygon falls
/// outside `12..=1024`, [`TrajectoryError::TimingLength`] for a `knot_dt` vector
/// of the wrong length, and [`TrajectoryError::InvalidValue`] for a boundary
/// vector of the wrong length or a non-positive interval.
pub fn complete_cubic_controls(
    action: &Tensor,
    start: &[BoundaryState],
    goal: &[BoundaryState],
    knot_dt: &[f32],
) -> Result<Tensor, TrajectoryError> {
    if action.rank() != 3 {
        return Err(TrajectoryError::shape(ShapeError::Rank {
            what: "action.control_points",
            expected: 3,
            got: action.shape().to_vec(),
        }));
    }
    let shape = action.shape();
    let (batch, action_count, dof) = (shape[0], shape[1], shape[2]);
    if batch == 0 || action_count == 0 || dof == 0 {
        return Err(TrajectoryError::shape(ShapeError::EmptyDimension {
            what: "action.control_points",
            shape: shape.to_vec(),
        }));
    }
    let count = action_count + 2 * CUBIC_DEGREE + 1;
    validate_control_count(count)?;
    if knot_dt.len() != batch {
        return Err(TrajectoryError::TimingLength {
            what: "uniform.knot_dt",
            expected: batch,
            got: knot_dt.len(),
        });
    }
    if start.len() != batch * dof || goal.len() != batch * dof {
        return Err(TrajectoryError::InvalidValue {
            what: "boundary state",
            detail: format!(
                "needs {batch} lanes of {dof} coordinates, found {} start and {} goal values",
                start.len(),
                goal.len()
            ),
        });
    }
    if knot_dt
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(TrajectoryError::InvalidValue {
            what: "uniform.knot_dt",
            detail: "intervals must be finite and positive".to_owned(),
        });
    }
    let mut data = vec![0.0; batch * count * dof];
    for lane in 0..batch {
        let actions = &action.data()[lane * action_count * dof..(lane + 1) * action_count * dof];
        let starts = &start[lane * dof..(lane + 1) * dof];
        let goals = &goal[lane * dof..(lane + 1) * dof];
        let lane_controls = &mut data[lane * count * dof..(lane + 1) * count * dof];
        for (index, state) in starts.iter().enumerate() {
            let support = start_support(*state, knot_dt[lane]);
            for (offset, value) in support.iter().enumerate() {
                lane_controls[offset * dof + index] = *value;
            }
        }
        for control in 0..action_count - 1 {
            let target = (BOUNDARY_SUPPORT + control) * dof;
            let source = control * dof;
            lane_controls[target..target + dof].copy_from_slice(&actions[source..source + dof]);
        }
        for (index, state) in goals.iter().enumerate() {
            let support = goal_support(*state, knot_dt[lane]);
            for (offset, value) in support.iter().enumerate() {
                lane_controls[(count - BOUNDARY_SUPPORT + offset) * dof + index] = *value;
            }
        }
    }
    Tensor::new(&[batch, count, dof], data).map_err(TrajectoryError::shape)
}
