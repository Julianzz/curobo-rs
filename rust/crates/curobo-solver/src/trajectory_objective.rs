// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Knot-space trajectory objective with an analytic gradient.
//!
//! [`TrajectoryObjective`] is the differentiable form of the trajectory
//! optimizer's cost: given the free control points of a complete cubic
//! polygon it evaluates the c-space bound term with its terminal joint-target
//! attraction, the scene-collision term, and the terminal tool-pose term, and
//! back-propagates the per-sample cotangents of those terms to the controls
//! through the cubic position basis. It implements [`curobo_optim::Objective`],
//! so a bounded quasi-Newton optimizer can hand it the control vector and
//! receive the cost and gradient that `TrajOptSolver` descends.
//!
//! # Parameterization and endpoints
//!
//! The free parameter is the **interior** control polygon: rows `1..K-1` of the
//! `[1, K, D]` controls, flattened row-major as `(K - 2) * D` values. The first
//! and last control rows are pinned to the caller's start and goal knots, so the
//! optimizer can never move those two points. That pins the control polygon, not
//! the geometric path endpoints: a complete cubic polygon stops short of its
//! supporting controls, so the terminal dense sample is
//! `1/6 * c[K-4] + 4/6 * c[K-3] + 1/6 * c[K-2]` with basis row
//! `[0, 1/6, 4/6, 1/6]` at span progress one. The pinned last control therefore
//! influences the endpoint but is not equal to it, which is exactly why the
//! terminal joint-target attraction is evaluated on the dense sample rather
//! than on the control row. Bounds apply to the interior rows only.
//!
//! The objective reads and writes only through the solver's existing c-space,
//! scene-collision, and tool-pose terms and its reusable dense workspace, so
//! evaluating it allocates nothing after construction.

use curobo_optim::{Objective, OptimError};
use curobo_trajectory::{CUBIC_SUPPORT, InterpolationPlan, cubic_basis, span_coordinate};
use curobo_types::GoalToolPose;

use crate::trajopt::{TrajOptError, TrajOptSolver};

/// Zero-allocation objective view over the solver's reusable buffers.
///
/// The motion planner's warmed pose path cannot allocate, so it cannot build a
/// [`TrajectoryObjective`] (whose buffers are owned). This view borrows the
/// caller's control, cotangent, and gradient buffers instead and splits the
/// polygon the same way [`TrajectoryObjective`] does: endpoint rows from the
/// caller, interior rows from the optimizer's iterate.
pub(crate) struct SolverObjective<'a, 'b> {
    /// Solver whose cost terms, workspace, and kinematics are reused.
    pub(crate) solver: &'a mut TrajOptSolver,
    /// Terminal tool goal of the tool-pose term.
    pub(crate) goal: &'b GoalToolPose,
    /// Pinned first control row in joint order.
    pub(crate) start: &'b [f32],
    /// Pinned last control row in joint order.
    pub(crate) end: &'b [f32],
    /// Goal joint configuration used by the terminal target attraction.
    pub(crate) target: &'b [f32],
    /// Full `[knot_count, dof]` control polygon scratch.
    pub(crate) controls: &'a mut [f32],
    /// `[samples, dof]` dense position cotangent scratch.
    pub(crate) position_gradient: &'a mut [f32],
    /// `[samples, dof]` dense velocity cotangent scratch.
    pub(crate) velocity_gradient: &'a mut [f32],
    /// `[samples, dof]` dense acceleration cotangent scratch.
    pub(crate) acceleration_gradient: &'a mut [f32],
    /// `[samples, dof]` dense jerk cotangent scratch.
    pub(crate) jerk_gradient: &'a mut [f32],
    /// `[knot_count, dof]` control cotangent scratch.
    pub(crate) control_gradient: &'a mut [f32],
}

impl SolverObjective<'_, '_> {
    /// Fill the polygon and evaluate the interior-row objective.
    fn evaluate_inner(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<TrajectoryObjectiveValue, TrajOptError> {
        let dof = self.start.len();
        let knot_count = self.solver.cfg().trajectory_steps + 1;
        let interior = knot_count.saturating_sub(2);
        if dof == 0 || position.len() != interior * dof {
            return Err(TrajOptError::InvalidInput(
                "the objective iterate does not match the control layout",
            ));
        }
        let control_len = knot_count * dof;
        if self.controls.len() != control_len {
            return Err(TrajOptError::InvalidInput(
                "the objective control scratch does not match the layout",
            ));
        }
        self.controls[..dof].copy_from_slice(self.start);
        self.controls[(knot_count - 1) * dof..].copy_from_slice(self.end);
        self.controls[dof..(knot_count - 1) * dof].copy_from_slice(position);
        self.solver.evaluate_objective(
            self.controls,
            self.goal,
            self.target,
            self.position_gradient,
            self.velocity_gradient,
            self.acceleration_gradient,
            self.jerk_gradient,
            self.control_gradient,
            gradient,
        )
    }
}

impl Objective for SolverObjective<'_, '_> {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let value = self
            .evaluate_inner(position, gradient)
            .map_err(objective_error)?;
        if !value.cost.is_finite() || gradient.iter().any(|entry| !entry.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "trajectory objective",
                value: value.cost,
            });
        }
        Ok(value.cost)
    }
}

/// Cost and per-term breakdown of one knot-space evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrajectoryObjectiveValue {
    /// Weighted total the optimizer descends.
    pub cost: f32,
    /// Joint-bound and terminal joint-target terms of the c-space cost.
    pub cspace_cost: f32,
    /// Scene-collision activation term.
    pub collision_cost: f32,
    /// Robot self-collision term.
    pub self_collision_cost: f32,
    /// Terminal tool-pose term.
    pub pose_cost: f32,
    /// Terminal tool position residual on the dense sample, in meters.
    pub position_error: f32,
    /// Terminal tool rotation residual on the dense sample, in radians.
    pub rotation_error: f32,
    /// Whether the dense path stays outside both collision margins.
    pub feasible: bool,
}

/// Differentiable total trajectory cost over interior control points.
///
/// Construct one per goal and reuse it across evaluations; every buffer it
/// needs is sized at construction. See the module docs for the parameter
/// layout.
pub struct TrajectoryObjective<'a> {
    solver: &'a mut TrajOptSolver,
    goal: GoalToolPose,
    start: Vec<f32>,
    end: Vec<f32>,
    controls: Vec<f32>,
    position_gradient: Vec<f32>,
    velocity_gradient: Vec<f32>,
    acceleration_gradient: Vec<f32>,
    jerk_gradient: Vec<f32>,
    control_gradient: Vec<f32>,
}

impl<'a> TrajectoryObjective<'a> {
    /// Build the objective for one goal and a fixed start/goal knot pair.
    ///
    /// `start` and `end` are the pinned first and last control rows in joint
    /// order. The number of free rows is the solver's configured
    /// `trajectory_steps - 1`; the cubic spline needs at least 12 controls in
    /// total, so a solver with fewer than 11 trajectory steps is rejected when
    /// the objective is evaluated.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::InvalidInput`] when either endpoint is not one
    /// state in joint order, and [`TrajOptError::InvalidConfig`] when the
    /// configured horizon cannot be derived.
    pub fn new(
        solver: &'a mut TrajOptSolver,
        goal: GoalToolPose,
        start: &[f32],
        end: &[f32],
    ) -> Result<Self, TrajOptError> {
        let dof = solver.kinematics().dof();
        if start.len() != dof || end.len() != dof {
            return Err(TrajOptError::InvalidInput(
                "start and end must be one control row in joint order",
            ));
        }
        let knot_count = solver.cfg().trajectory_steps + 1;
        let samples = solver
            .cfg()
            .max_samples()
            .map_err(TrajOptError::InvalidConfig)?;
        let control_len = knot_count * dof;
        Ok(Self {
            solver,
            goal,
            start: start.to_vec(),
            end: end.to_vec(),
            controls: vec![0.0; control_len],
            position_gradient: vec![0.0; samples * dof],
            velocity_gradient: vec![0.0; samples * dof],
            acceleration_gradient: vec![0.0; samples * dof],
            jerk_gradient: vec![0.0; samples * dof],
            control_gradient: vec![0.0; control_len],
        })
    }

    /// Number of control rows in the complete cubic polygon.
    pub fn knot_count(&self) -> usize {
        self.solver.cfg().trajectory_steps + 1
    }

    /// Length of the free parameter vector, `(knot_count - 2) * dof`.
    pub fn dimension(&self) -> usize {
        self.knot_count().saturating_sub(2) * self.start.len()
    }

    /// Joint dimension of one control row.
    pub fn dof(&self) -> usize {
        self.start.len()
    }

    /// Evaluate the objective and its gradient at `parameters`.
    ///
    /// `parameters` holds the interior control rows flattened row-major, and
    /// `gradient` receives the same layout. The pinned first and last rows come
    /// from the constructor, so they never appear in either vector.
    ///
    /// # Errors
    ///
    /// Returns [`TrajOptError::InvalidInput`] for a parameter or gradient of the
    /// wrong length or a non-finite evaluation, and the trajectory, kinematics,
    /// or cost errors of the underlying evaluation.
    pub fn evaluate(
        &mut self,
        parameters: &[f32],
        gradient: &mut [f32],
    ) -> Result<TrajectoryObjectiveValue, TrajOptError> {
        let dimension = self.dimension();
        if parameters.len() != dimension || gradient.len() != dimension {
            return Err(TrajOptError::InvalidInput(
                "the parameters and gradient must hold the interior control rows",
            ));
        }
        let dof = self.dof();
        let knot_count = self.knot_count();
        self.controls[..dof].copy_from_slice(&self.start);
        self.controls[(knot_count - 1) * dof..].copy_from_slice(&self.end);
        self.controls[dof..(knot_count - 1) * dof].copy_from_slice(parameters);
        gradient.fill(0.0);
        self.solver.evaluate_objective(
            &self.controls,
            &self.goal,
            &self.end,
            &mut self.position_gradient,
            &mut self.velocity_gradient,
            &mut self.acceleration_gradient,
            &mut self.jerk_gradient,
            &mut self.control_gradient,
            gradient,
        )
    }
}

impl Objective for TrajectoryObjective<'_> {
    fn value_and_gradient(
        &mut self,
        position: &[f32],
        gradient: &mut [f32],
    ) -> Result<f32, OptimError> {
        let value = self.evaluate(position, gradient).map_err(objective_error)?;
        if !value.cost.is_finite() || gradient.iter().any(|entry| !entry.is_finite()) {
            return Err(OptimError::NonFinite {
                field: "trajectory objective",
                value: value.cost,
            });
        }
        Ok(value.cost)
    }
}

/// Map a trajectory-optimizer failure onto the optimizer's error space.
fn objective_error(error: TrajOptError) -> OptimError {
    match error {
        TrajOptError::InvalidConfig(_) => OptimError::Numerical {
            what: "the trajectory objective configuration is invalid",
        },
        TrajOptError::InvalidInput(what) => OptimError::Numerical { what },
        _ => OptimError::Numerical {
            what: "the trajectory objective evaluation failed",
        },
    }
}

/// Back-propagate dense joint cotangents to the complete control polygon.
///
/// The dense position of sample `i` is the cubic position basis at the sample's
/// span coordinate applied to four consecutive controls, exactly as
/// `interpolate_into` writes it. Since only position enters the cost, the
/// transpose of that map is the position basis itself. `control_gradient` is
/// zeroed and then accumulates `weight * cotangent` per touch.
///
/// The per-sample span coordinate is recomputed from the plan's duration and
/// `sample_time`, which assumes [`curobo_types::TrajectoryTiming::Uniform`]
/// timing. A nonlinear time law would need its own progress inverse; that is
/// deferred to the retiming card (T6).
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_control_gradient(
    plan: &InterpolationPlan,
    knot_count: usize,
    dof: usize,
    knot_dt: f32,
    position: &[f32],
    velocity: &[f32],
    acceleration: &[f32],
    jerk: &[f32],
    control_gradient: &mut [f32],
) {
    control_gradient.fill(0.0);
    if knot_count < 4 || dof == 0 || plan.dof() != dof || knot_dt <= 0.0 || !knot_dt.is_finite() {
        return;
    }
    let spans = knot_count - 3;
    let duration = plan.duration();
    // The dense sample derivative of each basis row is the row itself divided
    // by the physical span time: the position row is unscaled, the velocity row
    // is `1/knot_dt`, the acceleration row `1/knot_dt^2`, and the jerk row
    // `1/knot_dt^3`. The centered gather in `sample_physical` contributes
    // nothing to these rows because every velocity, acceleration, and jerk
    // basis row sums to zero.
    let inv_dt = 1.0 / knot_dt;
    let inv_dt2 = inv_dt * inv_dt;
    let inv_dt3 = inv_dt2 * inv_dt;
    for index in 0..plan.samples() {
        let Some(seconds) = plan.sample_time(index) else {
            continue;
        };
        let progress = if duration > 0.0 {
            (seconds / duration).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let coordinate = span_coordinate(progress, spans);
        let basis = cubic_basis(coordinate.local);
        let base = index * dof;
        for (offset, weight) in basis.position.iter().enumerate().take(CUBIC_SUPPORT) {
            let control = coordinate.segment + offset;
            if control >= knot_count {
                continue;
            }
            let target = &mut control_gradient[control * dof..(control + 1) * dof];
            let weights = [
                *weight,
                basis.velocity[offset] * inv_dt,
                basis.acceleration[offset] * inv_dt2,
                basis.jerk[offset] * inv_dt3,
            ];
            for (joint, slot) in target.iter_mut().enumerate() {
                let at = base + joint;
                *slot += weights[0] * position[at]
                    + weights[1] * velocity[at]
                    + weights[2] * acceleration[at]
                    + weights[3] * jerk[at];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use curobo_types::{Tensor, TrajectoryTiming, UniformTiming};

    fn linear_spline(knot_count: usize, dof: usize) -> curobo_types::SplineTrajectory {
        curobo_types::SplineTrajectory::new(
            Tensor::zeros(&[1, knot_count, dof]).unwrap(),
            (0..dof).map(|index| format!("j{index}")).collect(),
            TrajectoryTiming::Uniform(
                UniformTiming::new(Tensor::new(&[1], vec![0.1]).unwrap()).unwrap(),
            ),
        )
        .unwrap()
    }

    #[test]
    fn control_adjoint_matches_the_derivative_matrices() {
        use curobo_trajectory::interpolate;
        use curobo_types::{SplineTrajectory, Tensor, TrajectoryTiming, UniformTiming};
        let knot_count = 12;
        let dof = 1;
        let knot_dt = 0.1f32;
        let base: Vec<f32> = (0..knot_count)
            .map(|index| 0.2 + 0.05 * index as f32)
            .collect();
        let samples = {
            let spline = SplineTrajectory::new(
                Tensor::new(&[1, knot_count, dof], base.clone()).unwrap(),
                vec!["j0".to_owned()],
                TrajectoryTiming::Uniform(
                    UniformTiming::new(Tensor::new(&[1], vec![knot_dt]).unwrap()).unwrap(),
                ),
            )
            .unwrap();
            let (state, plan) =
                interpolate(&spline, curobo_trajectory::InterpolationRequest::new(0.05)).unwrap();
            (plan.samples(), state.velocity().unwrap().data().to_vec())
        };
        let (count, _) = samples;
        let mut cotangent = vec![0.0f32; count];
        for (index, value) in cotangent.iter_mut().enumerate() {
            *value = 0.5 + index as f32 * 0.05;
        }
        let zeros = vec![0.0f32; count];
        let spline = SplineTrajectory::new(
            Tensor::new(&[1, knot_count, dof], base.clone()).unwrap(),
            vec!["j0".to_owned()],
            TrajectoryTiming::Uniform(
                UniformTiming::new(Tensor::new(&[1], vec![knot_dt]).unwrap()).unwrap(),
            ),
        )
        .unwrap();
        let plan =
            InterpolationPlan::new(&spline, curobo_trajectory::InterpolationRequest::new(0.05))
                .unwrap();
        let step = 1e-3f32;
        for channel in 0..3 {
            let mut control = vec![0.0f32; knot_count * dof];
            let position = zeros.clone();
            let mut velocity = zeros.clone();
            let mut acceleration = zeros.clone();
            let mut jerk = zeros.clone();
            match channel {
                0 => velocity = cotangent.clone(),
                1 => acceleration = cotangent.clone(),
                _ => jerk = cotangent.clone(),
            }
            accumulate_control_gradient(
                &plan,
                knot_count,
                dof,
                knot_dt,
                &position,
                &velocity,
                &acceleration,
                &jerk,
                &mut control,
            );
            let select = |state: &curobo_types::JointState, channel: usize| -> Vec<f32> {
                match channel {
                    0 => state.velocity().unwrap().data().to_vec(),
                    1 => state.acceleration().unwrap().data().to_vec(),
                    _ => state.jerk().unwrap().data().to_vec(),
                }
            };
            for index in 0..knot_count {
                let evaluate = |controls: &[f32]| -> f32 {
                    let spline = SplineTrajectory::new(
                        Tensor::new(&[1, knot_count, dof], controls.to_vec()).unwrap(),
                        vec!["j0".to_owned()],
                        TrajectoryTiming::Uniform(
                            UniformTiming::new(Tensor::new(&[1], vec![knot_dt]).unwrap()).unwrap(),
                        ),
                    )
                    .unwrap();
                    let (state, _) =
                        interpolate(&spline, curobo_trajectory::InterpolationRequest::new(0.05))
                            .unwrap();
                    let values = select(&state, channel);
                    values
                        .iter()
                        .zip(cotangent.iter())
                        .map(|(value, c)| value * c)
                        .sum::<f32>()
                };
                let mut plus = base.clone();
                plus[index] += step;
                let mut minus = base.clone();
                minus[index] -= step;
                let fd = (evaluate(&plus) - evaluate(&minus)) / (2.0 * step);
                let analytic = control[index];
                assert!(
                    (analytic - fd).abs() <= 5e-3 + 5e-3 * fd.abs(),
                    "channel {channel} control {index}: analytic {analytic} vs fd {fd}"
                );
            }
        }
    }

    #[test]
    fn control_adjoint_matches_the_position_matrix() {
        let knot_count = 12;
        let dof = 2;
        let spline = linear_spline(knot_count, dof);
        let plan =
            InterpolationPlan::new(&spline, curobo_trajectory::InterpolationRequest::new(0.05))
                .unwrap();
        let count = plan.samples() * dof;
        let mut sample = vec![0.0; count];
        for (index, value) in sample.iter_mut().enumerate() {
            *value = 1.0 + index as f32;
        }
        let zeros = vec![0.0f32; count];
        let mut control = vec![0.0; knot_count * dof];
        accumulate_control_gradient(
            &plan,
            knot_count,
            dof,
            0.1,
            &sample,
            &zeros,
            &zeros,
            &zeros,
            &mut control,
        );
        // The first and last control rows only receive their own basis weight;
        // every interior row is touched by the spans around it.
        assert!(control.iter().all(|value| value.is_finite()));
        assert!(control.chunks_exact(dof).any(|row| row[0] != 0.0));
        // The position basis rows sum to one, so the control weights conserve
        // the sample cotangents exactly.
        let total: f32 = control.chunks_exact(dof).map(|row| row[0]).sum();
        let expected: f32 = sample.iter().step_by(dof).sum();
        assert!((total - expected).abs() < 1e-3);

        // The derivative rows sum to zero, so adding them cannot move the
        // conserved position total; the combined call stays finite.
        let mut velocity = vec![0.0; count];
        let mut acceleration = vec![0.0; count];
        let mut jerk = vec![0.0; count];
        for index in 0..count {
            velocity[index] = 0.5 - index as f32 * 0.01;
            acceleration[index] = 0.25 + index as f32 * 0.001;
            jerk[index] = 0.125 - index as f32 * 0.0001;
        }
        let mut combined = vec![0.0; knot_count * dof];
        accumulate_control_gradient(
            &plan,
            knot_count,
            dof,
            0.1,
            &sample,
            &velocity,
            &acceleration,
            &jerk,
            &mut combined,
        );
        assert!(combined.iter().all(|value| value.is_finite()));
        let combined_total: f32 = combined.chunks_exact(dof).map(|row| row[0]).sum();
        assert!((combined_total - expected).abs() < 1e-2);
    }
}
